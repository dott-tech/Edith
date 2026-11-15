"""
brain.py - Eidith's brain.

How Eidith decides what to say (in this order):
1. Pending question: if Eidith just asked something ("Want another
   joke?", "Did you mean...?", "What's the answer?"), handle your answer.
2. Trivia: if your sentence almost exactly matches a known trivia
   question, answer it.
3. Two parts: if the message says two things, answer both.
4. Intent: if the classifier is confident AND the second opinion agrees,
   reply for that intent.
5. Trivia again: if the classifier wasn't sure, check whether it's a
   trivia question (with a lower bar).
6. Learning: if the classifier has a decent guess, ask "Did you mean...?".
   If it looks like a question nobody taught her, ask for the answer.
7. Fallback: say "I didn't get that" and log the sentence.

Two helpers make the classifier smarter:
- Second opinion: the classifier always picks SOME intent, even for
  sentences unlike anything it was trained on. So we also measure how
  similar the message is to the closest training example ("closeness").
  A not-so-sure guess is only trusted if the message is also close.
- Context: after Eidith asks "How about you?", a mood answer is likely, so
  those intents get a small boost ("expect_next" in intents.json).

All the words Eidith says live in data/intents.json and data/knowledge.json.
"""
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config
import skills
import train
from composer import Composer
from context import Conversation
from knowledge import KnowledgeBase
from learner import Learner
from gpt import Eidith_GPT
from replies import LearnedReplies, creative_safe

# Regex for "a word made of letters" (works for any alphabet, so Arabic later too)
WORD = r"[^\W\d_]+"

# Phrases people use before their name: "my name is Ali", "call me Ali", "I'm Ali"
NAME_PATTERN = re.compile(
    rf"(?:my name is|my name's|name's|the name is|call me|i go by|i am|i'm|im|this is|it's me,?|it's)\s+({WORD})",
    re.IGNORECASE)

# Words that are never a name (so "I'm tired" doesn't make you "Tired")
NOT_NAMES = {
    "hi", "hello", "hey", "yes", "no", "ok", "okay", "fine", "good", "great", "bad", "tired",
    "sad", "happy", "not", "just", "here", "back", "so", "very", "the", "a", "me", "you", "it",
    "called", "sorry", "really", "doing", "feeling", "bored", "sick", "thanks", "well", "hungry",
    "into", "going", "leaving", "studying", "done", "sure", "yeah", "nope", "my", "your", "our",
    "someone", "somebody", "everyone", "new", "next", "glad", "fine", "here",
}
# "ali here", "dott speaking"
NAME_HERE_PATTERN = re.compile(rf"^(?:hi |hey |hello )?({WORD})\s+(?:here|speaking)\b", re.IGNORECASE)

MOOD_PATTERN = re.compile(
    rf"(?:i'm|i am|im|i feel|feeling|i've been)\s+(?:so |really |very |a bit |kinda |pretty )?(not {WORD}|{WORD})",
    re.IGNORECASE)
FAVORITE_PATTERN = re.compile(
    rf"(?:favou?rite|fave?)\s+({WORD}(?:\s{WORD})?)\s+(?:is|are)\s+(.+)", re.IGNORECASE)
HOBBY_PATTERN = re.compile(
    r"(?:my hobby is|my hobbies are|in my free time i|i like to|i love to|i enjoy|i like|i love"
    r"|i'm into|im into|i play|i started|i'm learning to|i'm learning|im learning|i've been learning)\s+(.+)",
    re.IGNORECASE)
ROBOT_FAVORITE_PATTERN = re.compile(rf"(?:favou?rite|fave?)\s+({WORD}(?:\s{WORD})?)", re.IGNORECASE)
LIKES_PATTERN = re.compile(r"do you (?:like|love|enjoy)\s+(.+)", re.IGNORECASE)

# Sentences starting with these words (or ending in "?") are questions
QUESTION_WORDS = {"what", "whats", "what's", "who", "whos", "who's", "where", "when", "why",
                  "how", "which", "is", "are", "do", "does", "did", "can", "will"}
# "the answer is Lisbon" -> "Lisbon"
ANSWER_PREFIX = re.compile(r"^(?:it's|it is|its|the answer is|answer is|i think it's|that's|it was)\s+",
                           re.IGNORECASE)
SKIP_WORDS = {"skip", "i don't know", "i dont know", "idk", "no idea", "dunno", "not sure",
              "never mind", "nevermind", "pass", "no"}
# Intents Eidith never asks "did you mean...?" about
# (for trivia she offers to learn the answer instead)
NEVER_CONFIRM = {"yes", "no", "acknowledge", "what_about_you", "trivia", "out_of_scope"}

# SAFETY: messages about self-harm are caught by this rule BEFORE anything else,
# so they never depend on the classifier being confident. Better to catch too
# much here than too little.
CRISIS = re.compile(
    r"\b(?:kill(?:ing)? myself|suicid\w*|end(?:ing)? my life|end it all|(?:want|wanna|going) to die|"
    r"hurt(?:ing)? myself|cut(?:ting)? myself|don'?t want to (?:live|be alive)|"
    r"better off without me|never wake up|no reason to live)\b", re.IGNORECASE)

# Topics where "tell me more" means "I want to hear more from YOU"
LIFE_TOPICS = {"family", "school_life", "sports", "movies_tv", "video_games", "tech", "travel", "pets", "work",
               "study", "mood_bad", "mood_good", "good_news", "hobby", "favorite", "food", "weather", "bored"}
# Topics where Eidith gave her own opinion (so "why?" / "me too" are about her)
ROBOT_OPINIONS = {"robot_favorites", "likes_question", "robot_hobbies", "feelings_robot", "would_you_rather",
                  "music", "age", "body", "languages", "where_live"}
SAFE_TO_GUESS = {"out_of_scope", "politics_religion", "inappropriate"}
# Replies to these get sentence building (opener, callback, follow-up question)
COMPOSE_INTENTS = LIFE_TOPICS | {"music"}
# These end the conversation, so they need extra confidence (config.ENDING_CONFIDENCE)
ENDS_CONVERSATION = {"goodbye", "new_person"}
# "I ...", "my ...", "we ...": telling Eidith about your life
PERSONAL_STATEMENT = re.compile(r"^(?:i|i'm|im|i've|ive|i'd|i was|my|we|we're|we've|our|today|yesterday)\b",
                                re.IGNORECASE)
# Intents whose handlers save to memory or have special replies: always keep them
KEEP_HANDLER = {"mood_good", "mood_bad", "favorite", "hobby", "name", "good_news", "crisis"}
GIVE_UP = re.compile(r"\b(?:give up|i don'?t know|idk|no idea|tell me|skip|dunno|no clue)\b", re.IGNORECASE)

# Where a message can be cut into separate parts:
# "im good what should we talk about" -> "im good" + "what should we talk about"
CLAUSE_BREAK = re.compile(
    r"[.!?;,]+\s*"                                           # punctuation
    r"|\s+(?:but|and|also|plus|anyway)\s+"                    # joining words ("so" left out: "so tired")
    r"|\s+(?=(?:what|how|who|where|when|why)\b)",            # a new question starts
    re.IGNORECASE)
# Small reactions that don't need their own answer in a two-part message
MINOR_INTENTS = {"yes", "no", "acknowledge"}

# Answers to a yes/no question, judged by how they START:
# "yes because you keep asking", "kind of yes", "nah I'm good"
YES_START = re.compile(r"^(?:yes|yeah|yea|yep|yup|ya|sure|ok|okay|of course|definitely|absolutely"
                       r"|kind of|kinda|sort of|i guess|why not|go ahead|please)\b", re.IGNORECASE)
NO_START = re.compile(r"^(?:no|nope|nah|not really|not now|never)\b", re.IGNORECASE)
# "no, i'm saying i like your vibe" -> "i like your vibe"
CORRECTION = re.compile(
    r"^(?:no|nope|nah)\b[\s,.!]*(?:(?:i'?m|im|i\s+am|i\s+was)\s+saying|i\s+said|i\s+mean|i\s+meant|what\s+i\s+mean\s+is"
    r"|i'?m\s+talking\s+about)?"
    r"[\s,:]*(.+)$", re.IGNORECASE)


@dataclass
class Reply:
    text: str              # what Eidith says
    intent: str            # the intent used (or the classifier's best guess)
    confidence: float      # how sure it was (0.0 to 1.0)
    source: str = "intent"   # intent, follow-up, knowledge, learning, asking or fallback
    end_conversation: bool = False   # True when the user said goodbye
    closeness: float = None          # second opinion: similarity to the nearest training example


class Brain:
    def __init__(self, memory):
        if not config.MODEL_FILE.exists():
            raise SystemExit("No trained model found. Run:  python train.py")
        self._use_new_model(joblib.load(config.MODEL_FILE))
        self.knowledge = KnowledgeBase(config.KNOWLEDGE_FILE, config.TAUGHT_KNOWLEDGE_FILE)
        self.learner = Learner(on_new_model=self._use_new_model)

        with open(config.INTENTS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        self.intents = {intent["tag"]: intent for intent in data["intents"]}
        self.lines = data["lines"]

        self.memory = memory
        self.user = None          # profile of the person we're talking to
        self.last_said = {}       # last reply used per intent, to avoid repeats
        self.pending = None       # question Eidith just asked and is waiting on, if any
        self.turn = 0             # how many messages so far
        self.last_asked_turn = -100   # when Eidith last asked "did you mean...?"
        self.expected = set()     # intents likely to come next (context)

        # Intents that need extra code (memory, extracting words) instead of a plain reply
        self.special_handlers = {
            "name": self._handle_name,
            "mood_good": self._handle_mood,
            "mood_bad": self._handle_mood,
            "favorite": self._handle_favorite,
            "hobby": self._handle_hobby,
            "about_me": self._handle_about_me,
            "robot_favorites": self._handle_robot_favorites,
            "likes_question": self._handle_likes,
            "trivia": self._handle_trivia,
            "out_of_scope": self._handle_out_of_scope,
            "math": self._handle_math,
            "coin_flip": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                     result=skills.flip_coin()),
            "dice_roll": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                     result=skills.roll_dice(text)),
            "pick_number": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                       result=skills.pick_number(text)),
            "riddle": self._handle_riddle,
            "story": self._handle_story,
            "would_you_rather": self._handle_would_you_rather,
            "tell_more": self._handle_tell_more,
            "why_question": self._handle_why,
            "change_topic": lambda text, tag: self.say_line(
                "change_topic", suggestion=random.choice(self.lines["topic_suggestions"])),
            "repeat": self._handle_repeat,
            "me_too": lambda text, tag: self.say_line(
                "me_too_match" if self.context.topic in ROBOT_OPINIONS else "me_too_general"),
            "study": self._handle_study,
            "good_news": self._handle_good_news,
            "goodbye": self._handle_goodbye,
        }
        self.context = Conversation()   # what's happening in THIS conversation (context.py)
        self.composer = Composer(self.lines, self.intents)          # builds sentences (composer.py)
        self.learned = LearnedReplies() if config.USE_LEARNED_REPLIES else None   # replies.py
        self.gpt = Eidith_GPT() if config.USE_GPT else None                        # gpt.py (optional)
        self.special_handlers["creative"] = self._handle_creative

    # ---------- Understanding ----------

    def classify(self, text):
        """Return (best_intent, confidence), with the context boost applied."""
        model = self.model                      # (the learner may swap it any time)
        probabilities = model.predict_proba([text])[0]
        if self.expected:
            boost = np.array([config.CONTEXT_BOOST if tag in self.expected else 1.0 for tag in model.classes_])
            probabilities = probabilities * boost
            probabilities /= probabilities.sum()   # make them add up to 1 again
        best = probabilities.argmax()
        return model.classes_[best], float(probabilities[best])

    def closeness(self, text):
        """Second opinion: how similar is `text` to the closest training example? (0..1)"""
        features, vectors = self._index
        return float(cosine_similarity(features.transform([text]), vectors).max())

    def trusts(self, confidence, text):
        """Should Eidith act on the classifier's guess? Very sure: yes. Fairly
        sure: only if the message is also close to something she was trained on."""
        if confidence >= config.TRUST_CONFIDENCE:
            return True
        return confidence >= config.CONFIDENCE_THRESHOLD and self.closeness(text) >= config.MIN_CLOSENESS

    def extract_name(self, text, allow_bare=False):
        """Find a name in a sentence. allow_bare=True also accepts just 'Ali'."""
        for match in list(NAME_PATTERN.finditer(text)) + list(NAME_HERE_PATTERN.finditer(text)):
            word = match.group(1)
            if word.lower() not in NOT_NAMES:
                return word.capitalize()
        if allow_bare:
            words = re.findall(WORD, text)
            if 1 <= len(words) <= 2 and words[0].lower() not in NOT_NAMES:
                return words[0].capitalize()
        return None

    # ---------- Talking ----------

    def start_session(self, name):
        """Load (or create) this person's memory and return a welcome line."""
        is_new = not self.memory.knows(name)
        self.user = self.memory.get_or_create(name)
        self.memory.start_visit(self.user)
        self.pending = None
        self.context = Conversation()                 # a fresh conversation
        self.composer.new_conversation()
        self.expected = {"greeting", "how_are_you"}   # people usually start with these

        if is_new:
            return self.say_line("welcome_new")
        # Something from last time to follow up on? ("How did your exam go?")
        follow_up = self.user.pop("follow_up", None)
        if follow_up:
            self.memory.save()
            self.context.mentions["asked_about"] = follow_up   # so "i passed!" -> "congrats on your exam!"
            self.expected = {"good_news", "mood_good", "mood_bad"}
            return self.say_line("welcome_back_exam", event=follow_up)
        if self.user["last_mood_type"] == "bad":
            return self.say_line("welcome_back_mood_bad", mood=self.user["last_mood"])
        return self.say_line("welcome_back")

    def end_session(self):
        """Forget who we're talking to (their memory stays saved on disk).
        An upcoming event they mentioned is saved, to ask about next visit."""
        if self.user and self.context.mentions.get("event"):
            self.user["follow_up"] = self.context.mentions["event"]
            self.memory.save()
        self.user = None
        self.pending = None
        self.context = Conversation()

    def respond(self, text):
        self.turn += 1
        if CRISIS.search(text):
            # Safety first: never a joke, never "did you mean", never a guess
            self.pending = None
            reply = self._run_intent("crisis", text, 1.0, source="safety")
        else:
            reply = self._decide(text)
            # Sentence building: opener + answer + callback/follow-up question.
            # Not when she already asked something ("Want a joke?"): one question at a time.
            if reply.source == "intent" and reply.intent in COMPOSE_INTENTS and not self.pending:
                reply.text = self.composer.build(reply.text, reply.intent, text, self.user,
                                                 self.context.mentions, self.say_line)
        reply.closeness = self.closeness(text)
        # Remember this exchange (topic, things mentioned) for the rest of the conversation
        self.context.add(text, reply.intent if reply.source not in ("fallback", "asking") else reply.source,
                         reply.text)
        # Context for the next message: which intents does this reply make likely?
        last_intent = reply.intent.split(" + ")[-1]
        self.expected = set(self.intents.get(last_intent, {}).get("expect_next", []))
        # Conversations tend to stay on topic: "i have an exam" -> "wish me luck"
        if self.context.topic in LIFE_TOPICS:
            self.expected.add(self.context.topic)
        return reply

    def _decide(self, text):
        intent, confidence = self.classify(text)
        sure = self.trusts(confidence, text)
        # Ending the conversation by mistake is the worst error ("my friend is moving
        # away" is NOT "my friend wants to talk"), so it needs extra confidence
        if intent in ENDS_CONVERSATION and confidence < config.ENDING_CONFIDENCE:
            sure = False

        # 1. Eidith asked something last turn: is this the answer?
        #    (A question only waits for one answer, then it's forgotten.)
        pending, self.pending = self.pending, None
        if pending:
            reply = self._answer_pending(pending, text, intent, confidence, sure)
            if reply:
                return reply

        # 2. Near-exact trivia match
        answer, score, teacher, new_words = self._search_trivia(text)
        if score >= config.KNOWLEDGE_STRONG_MATCH:
            return self._trivia_reply(answer, score, teacher)

        # 3. Two things in one message? ("im good, what should we talk about")
        reply = self._respond_to_parts(text, whole_is_clear=sure)
        if reply:
            return reply

        # 4. Confident intent. For a statement about your life ("my phone fell in
        #    water" -> tech), a closely matching human reply is more specific than
        #    the general topic reply, so it gets the first chance.
        if sure:
            statement = not looks_like_question(text) and len(text.split()) >= 3
            if intent in LIFE_TOPICS and statement and self.learned:
                human_reply, similarity = self.learned.find(text, judge=self._gpt_judge)
                if human_reply and similarity >= config.LEARNED_REPLY_STRONG:
                    return Reply(human_reply, intent, similarity, "learned-reply")
            # A statement about your life ("i'm going to the gym") that only loosely
            # fits a topic gets a mood-matching reaction instead of a topic reply that
            # might not fit ("A trip! Take me with you."). Out-of-scope was trained on
            # REQUESTS ("book me a flight"), so it never answers a statement.
            if statement and PERSONAL_STATEMENT.match(text.strip()) and intent not in KEEP_HANDLER:
                loose_topic = intent in LIFE_TOPICS | {"friendship"} and confidence < config.PERSONAL_TOPIC_CONFIDENCE
                if loose_topic or intent == "out_of_scope":
                    return Reply(self.composer.react(text, self.say_line), intent, confidence, "reaction")
            return self._run_intent(intent, text, confidence)

        # 5. Not sure what it is, maybe it's trivia. But if the question has
        #    words no stored question has, a "pretty close" match is likely wrong.
        if score >= config.KNOWLEDGE_MATCH and not new_words:
            return self._trivia_reply(answer, score, teacher)

        # 6. Learning: ask the human instead of giving up, but not too often
        #    (being asked "did you mean...?" every message gets annoying fast)
        # Some guesses are safe to act on even when unsure, because the reply is
        # harmless: "that's not something I can do" or "I stay out of politics"
        personal = PERSONAL_STATEMENT.match(text.strip()) and not looks_like_question(text)
        if intent in SAFE_TO_GUESS and confidence >= config.ASK_THRESHOLD and not personal:
            return self._run_intent(intent, text, confidence)

        self._log_unknown(text, intent, confidence)
        # Something she has no intent for, like "my car broke down" (a statement,
        # not a question): reply like a human did in a real conversation (replies.py)
        statement = not looks_like_question(text) and len(text.split()) >= 3
        if statement and self.learned:
            human_reply, similarity = self.learned.find(text, judge=self._gpt_judge)
            if human_reply and similarity >= config.LEARNED_REPLY_MIN:
                return Reply(human_reply, intent, similarity, "learned-reply")

        rested = self.turn - self.last_asked_turn > config.ASK_COOLDOWN
        if rested and self.learner.can_teach(self.user):
            if confidence >= config.ASK_THRESHOLD and intent not in NEVER_CONFIRM:
                self.pending = {"type": "confirm", "text": text, "tag": intent}
                self.last_asked_turn = self.turn
                description = self.intents[intent]["description"]
                return Reply(self.say_line("confirm_ask", description=description),
                             intent, confidence, "asking")
            if looks_like_question(text):
                self.pending = {"type": "teach", "question": text}
                self.last_asked_turn = self.turn
                return Reply(self.say_line("teach_ask"), intent, confidence, "asking")

        # 7. A statement she didn't understand: build a safe, mood-matching reaction
        #    ("Oh no. That sounds rough. What happened?") instead of "I didn't get that"
        if statement:
            return Reply(self.composer.react(text, self.say_line), intent, confidence, "reaction")

        # 8. Give up politely
        return Reply(self.say_line("fallback"), intent, confidence, "fallback")

    def _search_trivia(self, text):
        """Search the knowledge base with the whole message AND each part of it,
        so "hmm, what's the capital of iraq" still finds the Iraq question."""
        candidates = [text] + [p for p in CLAUSE_BREAK.split(text) if p and re.search(WORD, p)]
        results = [self.knowledge.search(c) for c in candidates]
        # Highest score wins; on a tie, prefer the version with no unknown words
        return max(results, key=lambda result: (round(result[1], 2), not result[3]))

    def _respond_to_parts(self, text, whole_is_clear):
        """
        People often say two things at once: "im pretty good what should we
        talk about". The classifier only picks ONE intent per message, so we cut
        the message into parts and classify each part:
        - two different parts clearly understood -> answer both
        - the whole message is unclear, but ONE part is clear
          ("kind off but you are still pretty dumb") -> answer that part
        Otherwise return None.
        """
        parts = [p for p in CLAUSE_BREAK.split(text) if p and re.search(WORD, p)]
        if len(parts) < 2:
            return None
        understood = []
        for part in parts:
            tag, confidence = self.classify(part)
            known = [t for t, _, _ in understood]
            # Answering two things needs MORE certainty than answering one
            clear = confidence >= config.TWO_PART_THRESHOLD and self.trusts(confidence, part)
            if clear and tag not in MINOR_INTENTS and tag not in known:
                understood.append((tag, confidence, part))
        # A name switches to a different person: handle that on its own, not mixed in
        if "name" in [t for t, _, _ in understood]:
            return None
        if len(understood) == 1 and not whole_is_clear:
            tag, confidence, part = understood[0]
            return self._run_intent(tag, part, confidence, source="one part")
        if len(understood) < 2:
            return None

        first, second = understood[:2]
        reply1 = self._run_intent(first[0], first[2], first[1], ask_follow_up=False)
        reply2 = self._run_intent(second[0], second[2], second[1])
        return Reply(reply1.text + " " + reply2.text, f"{first[0]} + {second[0]}",
                     min(first[1], second[1]), "two-part",
                     end_conversation=reply1.end_conversation or reply2.end_conversation)

    def _answer_pending(self, pending, text, intent, confidence, sure):
        """Handle the answer to a question Eidith asked. Returns None if the
        person just moved on to something else."""
        answer = yes_or_no(text, intent, sure)
        if pending["type"] == "riddle":             # "What has keys but can't open locks?"
            riddle = pending["riddle"]
            if GIVE_UP.search(text):
                line = self.say_line("riddle_give_up", answer=riddle["a"])
            elif any(word in text.lower() for word in riddle["answers"]):
                line = self.say_line("riddle_right", answer=riddle["a"])
            else:
                line = self.say_line("riddle_wrong", answer=riddle["a"])
            return Reply(self._offer_another(line, "riddle", "another_riddle"), "riddle", 1.0, "game")

        if pending["type"] == "would_you_rather":   # "Fly or be invisible?"
            item = pending["item"]
            line = self.say_line("wyr_react", pick=item["pick"], why=item["why"])
            return Reply(self._offer_another(line, "would_you_rather", "another_wyr"),
                         "would_you_rather", 1.0, "game")

        if pending["type"] == "follow_up":          # "Want another joke?"
            if answer == "yes":
                return self._run_intent(pending["yes"], text, confidence, source="follow-up")
            if answer == "no":
                return Reply(self._pick("followup-no", pending["no"]), "no", confidence, "follow-up")

        elif pending["type"] == "confirm":          # "Did you mean...?"
            if answer == "yes":
                self.learner.learn_example(pending["text"], pending["tag"], self.user)
                reply = self._run_intent(pending["tag"], pending["text"], confidence, "learning")
                reply.text = self.say_line("learned_intent") + " " + reply.text
                return reply
            if answer == "no" or text.lower().strip(" .!") in SKIP_WORDS:
                # "no, I mean ..." -> they already said it another way: use that
                correction = CORRECTION.match(text.strip())
                if correction and len(correction.group(1).split()) >= 2:
                    return self._learn_from_correction(pending["text"], correction.group(1))
                # Wrong guess. If it was a question, offer to learn the answer instead.
                if looks_like_question(pending["text"]) and self.learner.can_teach(self.user):
                    self.pending = {"type": "teach", "question": pending["text"]}
                    return Reply(self.say_line("confirm_no_question"), "no", confidence, "learning")
                return Reply(self.say_line("confirm_no"), "no", confidence, "learning")

        elif pending["type"] == "teach":            # "What's the answer?"
            answer = clean(ANSWER_PREFIX.sub("", text.strip()), max_chars=300)
            if answer.lower() in SKIP_WORDS:
                return Reply(self.say_line("teach_skip"), "no", confidence, "learning")
            # If the "answer" is clearly a normal sentence (e.g. "tell me a joke"),
            # they moved on: don't save it as a fact.
            answer_intent, answer_confidence = self.classify(answer)
            if answer_confidence >= config.CONFIDENCE_THRESHOLD and answer_intent not in ("yes", "no"):
                return None
            self.knowledge.add_fact(pending["question"], answer, self.user["name"])
            return Reply(self.say_line("learned_fact", answer=answer), "teach", 1.0, "learning")

        return None

    def _learn_from_correction(self, original, correction):
        """
        Eidith guessed wrong, and the person corrected her in the same breath:
            "i like the vibe" -> "did you mean your hobby?" -> "no, i'm saying i like your vibe"
        1. Understand the correction like a normal message, and answer it.
        2. If the correction is a REWORDING of the original (similar words) and
           she understood it, the original meant the same thing: learn it.
           If it's a whole new request ("no, tell me a joke"), don't learn,
           or "i like the vibe" would wrongly become a joke request.
        """
        reply = self._decide(correction)
        understood = reply.source in ("intent", "one part") and reply.intent not in NEVER_CONFIRM
        # All features, including meaning vectors: rewordings often use different words
        features = self.model.named_steps["features"]
        similarity = float(cosine_similarity(features.transform([original]), features.transform([correction]))[0, 0])
        if understood and similarity >= config.CORRECTION_SIMILARITY:
            self.learner.learn_example(original, reply.intent, self.user)
            reply.text = self.say_line("learned_correction") + " " + reply.text
            reply.source = "learning"
        else:
            reply.text = self.say_line("correction_ack") + " " + reply.text
        return reply

    def _trivia_reply(self, answer, score, teacher):
        """Answer a trivia question. Facts people taught get credited, since
        Eidith can't check whether they're true."""
        if teacher is None:
            text = answer
        elif self.user and teacher.lower() == self.user["name"].lower():
            text = self.say_line("taught_answer_self", answer=answer)
        else:
            text = self.say_line("taught_answer", answer=answer, teacher=teacher)
        return Reply(text, "knowledge", score, "knowledge")

    def _use_new_model(self, model):
        """Use a (newly) trained model. Also called by the learner from its
        background thread when retraining finishes.
        For the second opinion we keep every training example as numbers
        ("vectors"), made with this model's own feature step."""
        examples, _ = train.get_examples(train.load_intents())
        features = train.closeness_features(model)     # words + letter chunks only
        index = (features, features.transform(examples))
        # Swap both at once, so the conversation never sees a half-updated brain
        self.model, self._index = model, index

    def say_line(self, key, **extra):
        """Say one of the fixed lines from intents.json (welcome, fallback, ...)."""
        return self._pick("line:" + key, self.lines[key], **extra)

    def _run_intent(self, tag, text, confidence, source="intent", ask_follow_up=True):
        """Build the reply for an intent, and ask its follow-up question if it has one."""
        if tag in self.special_handlers:
            answer = self.special_handlers[tag](text, tag)
        else:
            answer = self._pick("intent:" + tag, self.intents[tag]["replies"])

        follow_up = self.intents[tag].get("follow_up")
        if follow_up and ask_follow_up:
            answer += " " + self._pick("ask:" + tag, follow_up["ask"])
            self.pending = {"type": "follow_up", **follow_up}

        ends = tag in ("goodbye", "new_person")
        return Reply(answer, tag, confidence, source, end_conversation=ends)

    # ---------- Special intents ----------

    def _handle_name(self, text, tag):
        name = self.extract_name(text)
        if name is None:
            return self.say_line("name_missing")
        if self.user and name.lower() == self.user["name"].lower():
            return self.say_line("name_same")
        # A different name means a different person is talking now
        return self.start_session(name)

    def _handle_mood(self, text, tag):
        match = MOOD_PATTERN.search(text)
        default = "good" if tag == "mood_good" else "down"
        mood = match.group(1).lower() if match else default
        self.user["last_mood"] = mood
        self.user["last_mood_type"] = "good" if tag == "mood_good" else "bad"
        self.memory.save()
        return self._pick("intent:" + tag, self.intents[tag]["replies"], mood=mood)

    def _handle_favorite(self, text, tag):
        match = FAVORITE_PATTERN.search(text)
        if not match:
            return self.say_line("favorite_missing")
        thing = match.group(1).lower().replace("colour", "color")
        value = clean(match.group(2))
        self.user["facts"]["favorite " + thing] = value
        self.memory.save()
        return self._pick("intent:favorite", self.intents[tag]["replies"], thing=thing, value=value)

    def _handle_hobby(self, text, tag):
        match = HOBBY_PATTERN.search(text)
        if not match:
            return self.say_line("hobby_missing")
        value = clean(match.group(1))
        self.user["facts"]["hobby"] = value
        self.memory.save()
        return self._pick("intent:hobby", self.intents[tag]["replies"], value=value)

    def _handle_about_me(self, text, tag):
        parts = [self.say_line("about_me_start")]
        facts = self.user["facts"]
        for key, value in facts.items():
            if key.startswith("favorite "):
                thing = key[len("favorite "):]
                parts.append(self.say_line("about_me_favorite", thing=thing, value=value))
        if "hobby" in facts:
            parts.append(self.say_line("about_me_hobby", value=facts["hobby"]))
        if self.user["last_mood"]:
            parts.append(self.say_line("about_me_mood", mood=self.user["last_mood"]))
        if len(parts) == 1:
            parts.append(self.say_line("about_me_empty"))
        return " ".join(parts)

    def _handle_robot_favorites(self, text, tag):
        """'What's your favorite color?' -> look up Eidith's own favorite."""
        favorites = self.intents[tag]["favorites"]
        match = ROBOT_FAVORITE_PATTERN.search(text.replace("colour", "color"))
        if not match:
            return self._pick("intent:" + tag, self.intents[tag]["replies"])
        thing = match.group(1).lower()
        last_word = thing.split()[-1]          # "favorite color thing" -> try "color" too
        first_word = thing.split()[0]
        for key in (thing, first_word, last_word):
            if key in favorites:
                return favorites[key]
        return self._fill(favorites["default"], thing=first_word)

    def _handle_trivia(self, text, tag):
        """The classifier says this is a trivia question. Look it up; since we
        KNOW it's a trivia question, a looser match is fine. Not found -> ask
        to be taught (or admit she doesn't know)."""
        answer, score, teacher, new_words = self._search_trivia(text)
        if score >= config.TRIVIA_INTENT_MATCH and not new_words:
            return self._trivia_reply(answer, score, teacher).text
        self._log_unknown(text, tag, score)
        if self.learner.can_teach(self.user):
            self.pending = {"type": "teach", "question": text}
            return self.say_line("teach_ask")
        return self._pick("intent:trivia", self.intents[tag]["replies"])

    # ---------- Skills and games ----------

    def _handle_math(self, text, tag):
        try:
            solved = skills.solve_math(text)
        except ZeroDivisionError:
            return self.say_line("math_zero")
        if solved is None:
            return self.say_line("math_fail")
        expression, result = solved
        return self._pick("intent:math", self.intents[tag]["replies"], expression=expression, result=result)

    def _choose(self, key, items):
        """Pick a random item, but not the same one as last time."""
        choices = [item for item in items if item != self.last_said.get(key)] or items
        choice = random.choice(choices)
        self.last_said[key] = choice
        return choice

    def _offer_another(self, text, tag, ask_line):
        """Add 'Want another one?' and wait for yes/no."""
        self.pending = {"type": "follow_up", "yes": tag, "no": self.intents["no"]["replies"]}
        return text + " " + self.say_line(ask_line)

    def _handle_riddle(self, text, tag):
        riddle = self._choose("riddle", self.intents[tag]["riddles"])
        self.pending = {"type": "riddle", "riddle": riddle}    # wait for their guess
        return self.say_line("riddle_ask", question=riddle["q"])

    def _handle_story(self, text, tag):
        story = self._choose("story", self.intents[tag]["stories"])
        return self._offer_another(self.say_line("story_intro") + " " + story, "story", "another_story")

    def _handle_would_you_rather(self, text, tag):
        item = self._choose("wyr", self.intents[tag]["questions"])
        self.pending = {"type": "would_you_rather", "item": item}   # wait for their choice
        return self.say_line("wyr_ask", question=item["q"])

    # ---------- Conversation moves (they use the conversation context) ----------

    def _handle_tell_more(self, text, tag):
        """'Tell me more' about... whatever we were just talking about."""
        topic = self.context.topic
        if topic in ("fun_fact", "joke"):
            prefix = self.say_line("tell_more_" + topic)
            return prefix + " " + self._run_intent(topic, text, 1.0).text
        if topic in ("story", "riddle", "would_you_rather"):
            return self._run_intent(topic, text, 1.0).text
        if topic in ("knowledge", "trivia"):
            return self.say_line("tell_more_trivia")
        if topic in LIFE_TOPICS:
            return self.say_line("tell_more_topic")
        return self.say_line("tell_more_none")

    def _handle_why(self, text, tag):
        topic = self.context.topic
        if topic in ROBOT_OPINIONS:
            return self.say_line("why_robot")
        if topic in ("fun_fact", "knowledge", "trivia"):
            return self.say_line("why_fact")
        return self.say_line("why_general" if topic else "why_none")

    def _handle_repeat(self, text, tag):
        last = self.context.last_reply()
        return self.say_line("repeat", last=last) if last else self.say_line("repeat_none")

    def _handle_study(self, text, tag):
        """Exams & homework. 'Wish me luck' uses what they told us earlier."""
        if "luck" in text.lower():
            event = self.context.mentions.get("event")
            return self.say_line("luck_exam", event=event) if event else self.say_line("luck_general")
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _handle_good_news(self, text, tag):
        """'I passed!' -> if we know what it was about, say so."""
        event = self.context.mentions.get("event") or self.context.mentions.get("asked_about")
        if event:
            return self.say_line("good_news_event", event=event)
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _gpt_judge(self, message, reply):
        """How well a human reply fits the message, says Eidith's own GPT (None = no GPT)."""
        return self.gpt.judge(message, reply)[0] if self.gpt and self.gpt.ready else None

    def _handle_creative(self, text, tag):
        """Creative mode: her own GPT writes a reply, word by word, to what you said
        just before ("i got a new puppy" -> "That sounds like a lot of fun.").
        Only said if it passes the safety filter and matches your mood."""
        if not (self.gpt and self.gpt.ready):
            return self.say_line("creative_missing")
        earlier = [said for said, intent, _ in self.context.turns if intent != "creative"]
        prompt = earlier[-1] if earlier else "hi, how are you?"
        mood = self.composer.feeling(prompt)

        def accept(sentence):
            clash = {mood, self.composer.feeling(sentence)} == {"positive", "negative"}
            return creative_safe(sentence) and not clash      # no happy words for sad news

        sentence = self.gpt.write_best(prompt, accept)
        if not sentence:
            return self.say_line("creative_failed")
        return self.say_line("creative_intro", sentence=sentence, prompt=prompt)

    def _handle_goodbye(self, text, tag):
        """Say bye, and bring back something from this conversation."""
        parts = [self._pick("intent:" + tag, self.intents[tag]["replies"])]
        if self.context.mentions.get("event"):
            parts.append(self.say_line("goodbye_callback_exam", event=self.context.mentions["event"]))
        elif self.context.mentions.get("mood_bad"):
            parts.append(self.say_line("goodbye_callback_mood"))
        return " ".join(parts)

    def _handle_out_of_scope(self, text, tag):
        """She recognized the message is outside what she does (banking, errands,
        car repair...). Say so honestly. (Teaching answers only happens for
        trivia questions: "what's my bank balance" isn't a fact to teach.)"""
        self._log_unknown(text, tag, 1.0)
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _handle_likes(self, text, tag):
        """'Do you like cats?' -> reply about cats."""
        match = LIKES_PATTERN.search(text)
        if not match:
            return self._pick("intent:" + tag, self.intents[tag]["replies"], value="that")
        value = clean(match.group(1))
        if value.lower() in ("me", "me eidith"):
            return self.say_line("likes_me")
        return self._pick("intent:" + tag, self.intents[tag]["replies"], value=value)

    # ---------- Helpers ----------

    def _pick(self, key, options, **extra):
        """Pick a random reply, but never the same one twice in a row."""
        choices = [o for o in options if o != self.last_said.get(key)] or options
        template = random.choice(choices)
        self.last_said[key] = template
        return self._fill(template, **extra)

    def _fill(self, template, **extra):
        """Replace {placeholders} like {name}, and capitalize the start of each sentence
        ("Nice! playing chess is..." -> "Nice! Playing chess is...")."""
        text = template.format_map(SafeValues(self._values(**extra)))
        text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return text[0].upper() + text[1:]

    def _values(self, **extra):
        """Values that replies can use, like {name} or {time}."""
        now = datetime.now()
        values = {
            "robot": config.ROBOT_NAME,
            "name": self.user["name"] if self.user else "friend",
            "times": self.user["times_talked"] if self.user else 0,
            "first_met": self.user["first_met"] if self.user else "",
            "time": now.strftime("%I:%M %p").lstrip("0"),
            "date": now.strftime("%A, %B %d").replace(" 0", " "),
        }
        values.update(extra)
        return values

    def _log_unknown(self, text, guess, confidence):
        """Save sentences Eidith didn't understand, so you can add them to intents.json."""
        config.UNKNOWN_LOG.parent.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(config.UNKNOWN_LOG, "a", encoding="utf-8") as f:
            f.write(f"{stamp}\t{confidence:.2f}\t{guess}\t{text}\n")


class SafeValues(dict):
    """If a reply uses a {placeholder} we don't have, leave it as-is instead of crashing."""
    def __missing__(self, key):
        return "{" + key + "}"


def clean(value, max_chars=40):
    """Tidy up text we copied from the user: trim spaces, end punctuation,
    and a leading 'a/an/the' ("a bmw" -> "bmw"). Short values like a favorite
    food are capped at 40 characters; taught answers pass a bigger limit."""
    value = re.sub(r"^(?:a|an|the)\s+", "", value.strip(), flags=re.IGNORECASE)
    return value.strip(" .!?,")[:max_chars]


def yes_or_no(text, intent, sure):
    """Is this an answer to a yes/no question? Returns "yes", "no" or None.
    First check how the message starts ("yes because...", "kind of yes",
    "nah I'm good"), then fall back to what the classifier thinks."""
    start = text.strip().lower()
    if NO_START.match(start):
        return "no"
    if YES_START.match(start):
        return "yes"
    if sure and intent in ("yes", "no"):
        return intent
    return None


def looks_like_question(text):
    words = text.lower().split()
    return text.strip().endswith("?") or (len(words) >= 3 and words[0] in QUESTION_WORDS)
