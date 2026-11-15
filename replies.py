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
     reliable rule. Session C's own language model is meant to relax it.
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

GOOD_LISTENER = re.compile(r"\b(?:you|your|you're|that's|that|sounds|wow|oh|aw|nice|great|sorry|glad|hope)\b",
                           re.IGNORECASE)
SYMPATHY = re.compile(r"\b(?:sorry|oh no|sucks|tough|hard|terrible|awful|hope|hang in|that's bad|too bad|poor|ugh)\b",
                      re.IGNORECASE)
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
        self.meanings = np.load(config.LEARNED_REPLIES_FILE.with_suffix(".meanings.npy"), mmap_mode="r")
        self.meaning = MeaningVectors()
        self.mood = MeaningFeatures().fit([])
        self.last = None

    def find(self, text):
        """Return (reply, score) for the best human reply to `text`, or (None, 0)."""
        if not self.ready:
            return None, 0.0
        words = linear_kernel(self.vectorizer.transform([text.lower()]), self.matrix)[0]
        top = np.argpartition(words, -200)[-200:]                 # 200 best by shared words...
        meaning = self.meaning.transform([text]).toarray()[0].astype(np.float32)
        sims = (words[top] + np.asarray(self.meanings[top], dtype=np.float32) @ meaning) / 2   # ...then add meaning
        best = top[np.argsort(sims)[::-1][:20]]
        negative = self.mood._score(text)[1] > 0          # does the person sound sad/upset?
        mentioned = text.lower()
        scored = []
        for index, sim in zip(best, np.sort(sims)[::-1][:20]):
            reply = self.replies[index]
            if any(name.lower() not in mentioned for name in NAME.findall(reply)):
                continue                                   # made-up details ("Wow, Brazil?")
            if negative and DISMISSIVE.search(reply):
                continue                                   # "Oh, is that all?" to a sad message
            if new_subject_words(reply, text):
                continue                                   # the human changed the subject ("Let's go swimming.")
            bonus = 0.05 * bool(GOOD_LISTENER.search(reply)) + 0.05 * reply.endswith("?")
            if negative and SYMPATHY.search(reply):
                bonus += 0.1
            scored.append((sim + bonus, sim, reply))
        if not scored:
            return None, 0.0
        scored.sort(reverse=True)
        # A little variety: choose among replies almost as good as the best
        close = [s for s in scored if s[0] >= scored[0][0] - 0.03 and s[2] != self.last][:3] or scored[:1]
        _, sim, reply = random.choice(close)
        self.last = reply
        return reply, float(sim)
