"""
replies.py - "learned replies": small talk from 100,000 real human conversations.

Built by tools/build_replies.py (which also filters out anything a robot
couldn't honestly say, like "my wife" or "I work at a bank").

When you tell Eidith something she has no intent for ("my car broke down"),
she looks for the most similar things people said in real conversations,
and picks the best human reply ("Oh no! What happened to it?").

How the best reply is chosen:
1. Similarity of your message to each stored message, two ways:
   shared words (TF-IDF) and meaning (FastText vectors). Averaged.
2. The 20 best matches are checked and re-ranked:
   - NO NEW SUBJECT: in the dataset, the human who replied sometimes changed
     the subject ("i'm going to the gym" -> "Do you have any pets?"). So a
     reply is only used if every meaningful word in it is one YOU said, or
     a general word like "happened" or "find" ("That really sucks. Did you
     find it?", "Oh no! Not again.").
     We tested smarter checks (meaning similarity, the classifier's topic):
     they couldn't reliably tell good from bad, so we chose the strict,
     reliable rule. Eidith's own GPT (gpt.py) relaxes it: a reply with a new subject
     is allowed if the GPT judge says it really fits (config.GPT_FIT_MIN).
   - NO MADE-UP DETAILS: replies naming things you didn't mention
     ("Wow, Brazil?") are dropped.
   - RIGHT MOOD: if your message is negative, sympathetic replies win.
   - GOOD LISTENER: a bonus for reacting to YOU or asking you a question.
3. A small random choice among the top few, so she doesn't always say the
   same thing.
"""
import pickle
import random
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import linear_kernel

import config
from features import MeaningFeatures, MeaningVectors, tokenize

# ---------- The robot-safe filter (used by tools/build_replies.py and creative mode) ----------

# Things a robot CAN honestly say about itself. Removed before the "claims" check.
SAFE_FIRST_PERSON = re.compile(
    r"\b(?:i'?m (?:so )?sorry|i'?m (?:so )?glad|i'?m happy for you|i'?m proud of you|i'?m sure|i hope|i think|"
    r"i bet|i know|i understand|i see|i agree|i love that|i like that|i can imagine|i can'?t imagine|"
    r"i'?d love to|i wish you|i believe|i guess|i mean|i would|i'?d say|i'?d be|i'?m not sure|i don'?t know|"
    r"let me know|tell me)\b", re.IGNORECASE)
# Claims about the speaker's life: if any of these remain, the reply is dropped
CLAIMS = re.compile(r"\b(?:i|me|my|mine|myself|we|us|our|ours|i'm|im|i've|ive|i'll|i'd|we're|we've)\b", re.IGNORECASE)
# Topics a family-friendly robot shouldn't bring up
BLOCKED = re.compile(r"\b(?:sex\w*|fuck\w*|shit\w*|damn|hell|bitch\w*|ass|crap|drunk|beer|wine|vodka|alcohol|"
                     r"weed|drugs?|smok\w*|cigarette\w*|kill\w*|gun\w*|die|died|dead|death|suicide|church|god|"
                     r"jesus|bible|pray\w*|politic\w*|trump|obama|vote|girlfriend|boyfriend|wife|husband|date|dating|"
                     r"kiss\w*|naked|hot|sexy|marry|married)\b", re.IGNORECASE)
ANSWERS_A_QUESTION = re.compile(r"^(?:yes|yeah|yep|yup|no|nope|nah|sure|ok|okay|of course|not really|definitely)\b",
                                re.IGNORECASE)
# DailyDialog has role-plays (hotel desk, shop clerk...): "Please go upstairs, sir."
ROLE_PLAY = re.compile(r"\b(?:sir|madam|ma'am|mr|mrs|miss|ms|room|hotel|brochure|ticket\w*|passport|reservation\w*|"
                       r"receipt|cash|credit|card|order|menu|bill|deposit|account|form|sign|signature|guest\w*|"
                       r"customer\w*|bottoms up|cheers|excuse)\b", re.IGNORECASE)


def robot_safe(reply):
    """Can Eidith say this without lying about having a life, or being inappropriate?"""
    words = reply.split()
    if not 3 <= len(words) <= 25 or re.search(r"\d", reply) or BLOCKED.search(reply) or ROLE_PLAY.search(reply):
        return False
    if ANSWERS_A_QUESTION.match(reply):
        return False      # Eidith uses these replies for statements, so "Yes, ..." answers nobody
    without_safe = SAFE_FIRST_PERSON.sub(" ", reply)
    return not CLAIMS.search(without_safe)


# Things Eidith may say about HERSELF (in creative mode): her mood, being a robot, likes
ROBOT_OK = re.compile(r"\bi'?m (?:a robot|so happy|good|great|fine|okay|ok|happy|excited|ready|doing (?:good|great|well|fine))\b"
                      r"|\bi am (?:a robot|good|great|fine|okay|happy|excited|doing \w+)\b|\bi (?:love|like) (?:to )?\w+",
                      re.IGNORECASE)


def creative_safe(sentence):
    """The filter for sentences Eidith's GPT wrote itself: same safety rules as
    robot_safe (no blocked topics, no made-up life details), but she may talk
    about her own mood and likes ("I'm good, how about you?")."""
    if not 3 <= len(sentence.split()) <= 20 or re.search(r"\d", sentence):
        return False
    if BLOCKED.search(sentence) or ROLE_PLAY.search(sentence):
        return False
    return not CLAIMS.search(SAFE_FIRST_PERSON.sub(" ", ROBOT_OK.sub(" ", sentence)))


# ---------- Choosing a reply ----------

GOOD_LISTENER = re.compile(r"\b(?:you|your|you're|that's|that|sounds|wow|oh|aw|nice|great|sorry|glad|hope)\b",
                           re.IGNORECASE)
SYMPATHY = re.compile(r"\b(?:sorry|oh no|sucks|tough|hard|terrible|awful|hope|hang in|that's bad|too bad|poor|ugh)\b",
                      re.IGNORECASE)
# Pet names from family conversations (many SODA dialogues are parent and child)
PET_NAME = re.compile(r"(?:,|^)\s*(?:honey|sweetie|sweetheart|dear|darling|babe|baby|son|kiddo|mom|mommy|dad|daddy|sis|"
                      r"grandma|grandpa|my love|love|young man|young lady)\b[!.?,]?", re.IGNORECASE)
DISMISSIVE = re.compile(r"\b(?:is that all|so what|who cares|whatever|big deal)\b", re.IGNORECASE)
NAME = re.compile(r"(?<!^)(?<![.!?] )\b[A-Z][a-z]+\b")   # a capitalized word that doesn't start a sentence
# General words that don't change the subject
GENERAL = set("""like think feel happen happened happening going get got make made know sound sounds good great nice
fun really kind long much many time find found okay well enjoy hope sorry glad sucks bad tough hard awesome cool wow
aw oh yeah lot day today new try tell said say want did does doing thing things way sure exactly maybe better best
love lovely cute pretty sad happy excited proud interesting exciting scary fine luck lucky glad terrible awful
wonderful amazing congratulations congrats exciting worry worried soon""".split())


def new_subject_words(reply, text):
    """Meaningful words in the reply that the person didn't say ("pets" for a gym message).
    Words count as the same if they start the same way ("cleaned" ~ "clean")."""
    said = {w[:4] for w in tokenize(text)}
    return [w for w in tokenize(reply)
            if w not in ENGLISH_STOP_WORDS and w not in GENERAL and len(w) > 2 and w[:4] not in said]


class LearnedReplies:
    def __init__(self):
        self.ready = config.LEARNED_REPLIES_FILE.exists()
        if not self.ready:
            return                       # optional: Eidith works without them
        with open(config.LEARNED_REPLIES_FILE, "rb") as f:
            data = pickle.load(f)
        self.vectorizer, self.matrix = data["vectorizer"], data["matrix"]
        self.replies, self.messages = data["replies"], data["messages"]
        self.befores = data.get("befores")     # what was said BEFORE each message (newer files only)
        self.meanings = np.load(config.LEARNED_REPLIES_FILE.with_suffix(".meanings.npy"), mmap_mode="r")
        self.meaning = MeaningVectors()
        self.mood = MeaningFeatures().fit([])
        self.last = None

    def find(self, text, judge=None, before=None):
        """Return (reply, score) for the best human reply to `text`, or (None, 0).
        judge(message, reply) -> fit: Eidith's own tiny GPT (gpt.py). With it, a reply
        that adds a new subject ("Did you go shopping?" for the market) can still be
        used if the GPT says it really fits the message.
        before: what Eidith said just before `text`. Replies whose conversation also
        had something similar before get a small bonus: the reply fits the WHOLE
        exchange, not just the last message."""
        if not self.ready:
            return None, 0.0
        # shared words: one sparse matrix product (5x faster than linear_kernel on 600k rows)
        words = (self.matrix @ self.vectorizer.transform([text.lower()]).T).toarray().ravel()
        top = np.argpartition(words, -200)[-200:]                 # 200 best by shared words...
        meaning = self.meaning.transform([text]).toarray()[0].astype(np.float32)
        sims = (words[top] + np.asarray(self.meanings[top], dtype=np.float32) @ meaning) / 2   # ...then add meaning
        best = top[np.argsort(sims)[::-1][:20]]
        negative = self.mood._score(text)[1] > 0          # does the person sound sad/upset?
        mentioned = text.lower()
        context = {}
        if before and self.befores:
            earlier = [self.befores[i] for i in best]
            if any(earlier):
                similar = linear_kernel(self.vectorizer.transform([before.lower()]), self.vectorizer.transform(earlier))[0]
                context = {i: s for i, s in zip(best, similar)}
        # Replies that change the subject need the GPT judge: judge them all in ONE batch
        # (measured: 20 judge calls one by one took ~300 ms; one batch ~20 ms)
        fits = {}
        if judge is not None and hasattr(judge, "many"):
            needs = [self.replies[i] for i in best if new_subject_words(self.replies[i], text)]
            fits = dict(zip(needs, judge.many(text, needs))) if needs else {}
        scored = []
        for index, sim in zip(best, np.sort(sims)[::-1][:20]):
            reply = self.replies[index]
            if any(name.lower() not in mentioned for name in NAME.findall(reply)):
                continue                                   # made-up details ("Wow, Brazil?")
            if negative and DISMISSIVE.search(reply):
                continue                                   # "Oh, is that all?" to a sad message
            if PET_NAME.search(reply):
                continue                                   # "That's amazing, honey!": she's not your mom
            bonus = 0.05 * bool(GOOD_LISTENER.search(reply)) + 0.05 * reply.endswith("?")
            if new_subject_words(reply, text):
                # the human may have changed the subject ("Let's go swimming."):
                # only allowed if the GPT judge says the reply really fits
                fit = fits[reply] if reply in fits else (judge(text, reply) if judge else None)
                if fit is None or fit < config.GPT_FIT_MIN:
                    continue
                bonus -= 0.02                              # slightly prefer replies that needed no judge
            if negative and SYMPATHY.search(reply):
                bonus += 0.1
            bonus += config.CONTEXT_REPLY_BONUS * context.get(index, 0.0)   # the earlier turn matched too
            scored.append((sim + bonus, sim, reply))
        if not scored:
            return None, 0.0
        scored.sort(reverse=True)
        # A little variety: choose among replies almost as good as the best
        close = [s for s in scored if s[0] >= scored[0][0] - 0.03 and s[2] != self.last][:3] or scored[:1]
        _, sim, reply = random.choice(close)
        self.last = reply
        return reply, float(sim)
