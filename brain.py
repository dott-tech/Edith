"""
brain.py - Eidith's brain.

How Eidith decides what to say (in this order):
1. Pending question: if Eidith just asked something ("Want another
   joke?", "Did you mean...?", "What's the answer?"), handle your answer.
2. Trivia: if your sentence almost exactly matches a known trivia
   question, answer it.
3. Intent: if the classifier is confident, reply for that intent.
4. Trivia again: if the classifier wasn't sure, check whether it's a
   trivia question (with a lower bar).
5. Learning: if the classifier has a decent guess, ask "Did you mean...?".
   If it looks like a question nobody taught her, ask for the answer.
6. Fallback: say "I didn't get that" and log the sentence.

All the words Eidith says live in data/intents.json and data/knowledge.json.
"""
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime

import joblib

import config
from knowledge import KnowledgeBase
from learner import Learner

# Regex for "a word made of letters" (works for any alphabet, so Arabic later too)
WORD = r"[^\W\d_]+"

# Phrases people use before their name: "my name is Ali", "call me Ali", "I'm Ali"
NAME_PATTERN = re.compile(
    rf"(?:my name is|my name's|name's|the name is|call me|i go by|i am|i'm|im|this is|it's)\s+({WORD})",
    re.IGNORECASE)

# Words that are never a name (so "I'm tired" doesn't make you "Tired")
NOT_NAMES = {
    "hi", "hello", "hey", "yes", "no", "ok", "okay", "fine", "good", "great", "bad", "tired",
    "sad", "happy", "not", "just", "here", "back", "so", "very", "the", "a", "me", "you", "it",
    "called", "sorry", "really", "doing", "feeling", "bored", "sick", "thanks", "well", "hungry",
    "into", "going", "leaving", "studying", "done", "sure", "yeah", "nope",
}

MOOD_PATTERN = re.compile(
    rf"(?:i'm|i am|im|i feel|feeling|i've been)\s+(?:so |really |very |a bit |kinda |pretty )?(not {WORD}|{WORD})",
    re.IGNORECASE)
FAVORITE_PATTERN = re.compile(
    rf"(?:favou?rite|fav)\s+({WORD}(?:\s{WORD})?)\s+(?:is|are)\s+(.+)", re.IGNORECASE)
HOBBY_PATTERN = re.compile(
    r"(?:my hobby is|my hobbies are|in my free time i|i like to|i love to|i enjoy|i like|i love"
    r"|i'm into|im into|i play)\s+(.+)", re.IGNORECASE)
ROBOT_FAVORITE_PATTERN = re.compile(rf"(?:favou?rite|fav)\s+({WORD}(?:\s{WORD})?)", re.IGNORECASE)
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
NEVER_CONFIRM = {"yes", "no", "acknowledge", "what_about_you"}


@dataclass
class Reply:
    text: str              # what Eidith says
    intent: str            # the intent used (or the classifier's best guess)
    confidence: float      # how sure it was (0.0 to 1.0)
    source: str = "intent"   # intent, follow-up, knowledge, learning, asking or fallback
    end_conversation: bool = False   # True when the user said goodbye


class Brain:
    def __init__(self, memory):
        if not config.MODEL_FILE.exists():
            raise SystemExit("No trained model found. Run:  python train.py")
        self.model = joblib.load(config.MODEL_FILE)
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
        }

    # ---------- Understanding ----------

    def classify(self, text):
        """Return (best_intent, confidence)."""
        probabilities = self.model.predict_proba([text])[0]
        best = probabilities.argmax()
        return self.model.classes_[best], float(probabilities[best])

    def extract_name(self, text, allow_bare=False):
        """Find a name in a sentence. allow_bare=True also accepts just 'Ali'."""
        for match in NAME_PATTERN.finditer(text):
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

        if is_new:
            return self.say_line("welcome_new")
        if self.user["last_mood_type"] == "bad":
            return self.say_line("welcome_back_mood_bad", mood=self.user["last_mood"])
        return self.say_line("welcome_back")

    def end_session(self):
        """Forget who we're talking to (their memory stays saved on disk)."""
        self.user = None
        self.pending = None

    def respond(self, text):
        intent, confidence = self.classify(text)
        sure = confidence >= config.CONFIDENCE_THRESHOLD

        # 1. Eidith asked something last turn: is this the answer?
        #    (A question only waits for one answer, then it's forgotten.)
        pending, self.pending = self.pending, None
        if pending:
            reply = self._answer_pending(pending, text, intent, confidence, sure)
            if reply:
                return reply

        # 2. Near-exact trivia match
        answer, score, teacher, new_words = self.knowledge.search(text)
        if score >= config.KNOWLEDGE_STRONG_MATCH:
            return self._trivia_reply(answer, score, teacher)

        # 3. Confident intent
        if sure:
            return self._run_intent(intent, text, confidence)

        # 4. Not sure what it is, maybe it's trivia. But if the question has
        #    words no stored question has, a "pretty close" match is likely wrong.
        if score >= config.KNOWLEDGE_MATCH and not new_words:
            return self._trivia_reply(answer, score, teacher)

        # 5. Learning: ask the human instead of giving up
        self._log_unknown(text, intent, confidence)
        if self.learner.can_teach(self.user):
            if confidence >= config.ASK_THRESHOLD and intent not in NEVER_CONFIRM:
                self.pending = {"type": "confirm", "text": text, "tag": intent}
                description = self.intents[intent]["description"]
                return Reply(self.say_line("confirm_ask", description=description),
                             intent, confidence, "asking")
            if looks_like_question(text):
                self.pending = {"type": "teach", "question": text}
                return Reply(self.say_line("teach_ask"), intent, confidence, "asking")

        # 6. Give up politely
        return Reply(self.say_line("fallback"), intent, confidence, "fallback")

    def _answer_pending(self, pending, text, intent, confidence, sure):
        """Handle the answer to a question Eidith asked. Returns None if the
        person just moved on to something else."""
        if pending["type"] == "follow_up":          # "Want another joke?"
            if sure and intent == "yes":
                return self._run_intent(pending["yes"], text, confidence, source="follow-up")
            if sure and intent == "no":
                return Reply(self._pick("followup-no", pending["no"]), "no", confidence, "follow-up")

        elif pending["type"] == "confirm":          # "Did you mean...?"
            if sure and intent == "yes":
                self.learner.learn_example(pending["text"], pending["tag"], self.user)
                reply = self._run_intent(pending["tag"], pending["text"], confidence, "learning")
                reply.text = self.say_line("learned_intent") + " " + reply.text
                return reply
            if (sure and intent == "no") or text.lower().strip(" .!") in SKIP_WORDS:
                # Wrong guess. If it was a question, offer to learn the answer instead.
                if looks_like_question(pending["text"]) and self.learner.can_teach(self.user):
                    self.pending = {"type": "teach", "question": pending["text"]}
                    return Reply(self.say_line("confirm_no_question"), "no", confidence, "learning")
                return Reply(self.say_line("confirm_no"), "no", confidence, "learning")

        elif pending["type"] == "teach":            # "What's the answer?"
            answer = clean(ANSWER_PREFIX.sub("", text.strip()))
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
        """Called by the learner (from its background thread) when retraining finishes.
        Swapping one variable is instant, so the conversation never notices."""
        self.model = model

    def say_line(self, key, **extra):
        """Say one of the fixed lines from intents.json (welcome, fallback, ...)."""
        return self._pick("line:" + key, self.lines[key], **extra)

    def _run_intent(self, tag, text, confidence, source="intent"):
        """Build the reply for an intent, and ask its follow-up question if it has one."""
        if tag in self.special_handlers:
            answer = self.special_handlers[tag](text, tag)
        else:
            answer = self._pick("intent:" + tag, self.intents[tag]["replies"])

        follow_up = self.intents[tag].get("follow_up")
        if follow_up:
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
        """Replace {placeholders} like {name} and capitalize the first letter."""
        text = template.format_map(SafeValues(self._values(**extra)))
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


def clean(value):
    """Tidy up text we copied from the user: trim spaces and end punctuation."""
    return value.strip(" .!?,")[:40]


def looks_like_question(text):
    words = text.lower().split()
    return text.strip().endswith("?") or (len(words) >= 3 and words[0] in QUESTION_WORDS)
