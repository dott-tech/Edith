"""
brain.py - Eidith's brain.

1. classify(): uses the trained model to guess the intent of a sentence.
2. respond(): picks a reply for that intent, fills in details like the
   person's name or the time, and updates memory when the user tells
   Eidith something about themselves.

All the actual words Eidith says live in data/intents.json, not here.
"""
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime

import joblib

import config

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
    "called", "sorry", "really", "doing", "feeling", "bored", "sick", "thanks", "well",
}

MOOD_PATTERN = re.compile(
    rf"(?:i'm|i am|im|i feel|feeling|i've been)\s+(?:so |really |very |a bit |kinda |pretty )?(not {WORD}|{WORD})",
    re.IGNORECASE)

FAVORITE_PATTERN = re.compile(
    rf"favou?rite\s+({WORD}(?:\s{WORD})?)\s+(?:is|are)\s+(.+)", re.IGNORECASE)

HOBBY_PATTERN = re.compile(
    r"(?:my hobby is|my hobbies are|in my free time i|i like to|i love to|i enjoy|i like|i love"
    r"|i'm into|im into|i play)\s+(.+)", re.IGNORECASE)


@dataclass
class Reply:
    text: str              # what Eidith says
    intent: str            # the classifier's best guess
    confidence: float      # how sure it was (0.0 to 1.0)
    is_fallback: bool = False        # True if confidence was too low
    end_conversation: bool = False   # True when the user said goodbye


class Brain:
    def __init__(self, memory):
        if not config.MODEL_FILE.exists():
            raise SystemExit("No trained model found. Run:  python train.py")
        self.model = joblib.load(config.MODEL_FILE)

        with open(config.INTENTS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        self.replies = {intent["tag"]: intent.get("replies", []) for intent in data["intents"]}
        self.lines = data["lines"]

        self.memory = memory
        self.user = None          # profile of the person we're talking to
        self.last_said = {}       # last reply used per intent, to avoid repeats

        # Intents that need extra code (memory updates) instead of a plain reply
        self.special_handlers = {
            "name": self._handle_name,
            "mood_good": self._handle_mood,
            "mood_bad": self._handle_mood,
            "favorite": self._handle_favorite,
            "hobby": self._handle_hobby,
            "about_me": self._handle_about_me,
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

        if is_new:
            return self.say_line("welcome_new")
        if self.user["last_mood_type"] == "bad":
            return self.say_line("welcome_back_mood_bad", mood=self.user["last_mood"])
        return self.say_line("welcome_back")

    def respond(self, text):
        intent, confidence = self.classify(text)

        if confidence < config.CONFIDENCE_THRESHOLD:
            self._log_unknown(text, intent, confidence)
            return Reply(self.say_line("fallback"), intent, confidence, is_fallback=True)

        if intent in self.special_handlers:
            answer = self.special_handlers[intent](text, intent)
        else:
            answer = self._pick("intent:" + intent, self.replies[intent])

        return Reply(answer, intent, confidence, end_conversation=(intent == "goodbye"))

    def say_line(self, key, **extra):
        """Say one of the fixed lines from intents.json (welcome, fallback, ...)."""
        return self._pick("line:" + key, self.lines[key], **extra)

    # ---------- Special intents ----------

    def _handle_name(self, text, intent):
        name = self.extract_name(text)
        if name is None:
            return self.say_line("name_missing")
        if self.user and name.lower() == self.user["name"].lower():
            return self.say_line("name_same")
        # A different name means a different person is talking now
        return self.start_session(name)

    def _handle_mood(self, text, intent):
        match = MOOD_PATTERN.search(text)
        default = "good" if intent == "mood_good" else "down"
        mood = match.group(1).lower() if match else default
        self.user["last_mood"] = mood
        self.user["last_mood_type"] = "good" if intent == "mood_good" else "bad"
        self.memory.save()
        return self._pick("intent:" + intent, self.replies[intent], mood=mood)

    def _handle_favorite(self, text, intent):
        match = FAVORITE_PATTERN.search(text)
        if not match:
            return self.say_line("favorite_missing")
        thing = match.group(1).lower()
        value = clean(match.group(2))
        self.user["facts"]["favorite " + thing] = value
        self.memory.save()
        return self._pick("intent:favorite", self.replies[intent], thing=thing, value=value)

    def _handle_hobby(self, text, intent):
        match = HOBBY_PATTERN.search(text)
        if not match:
            return self.say_line("hobby_missing")
        value = clean(match.group(1))
        self.user["facts"]["hobby"] = value
        self.memory.save()
        return self._pick("intent:hobby", self.replies[intent], value=value)

    def _handle_about_me(self, text, intent):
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

    # ---------- Helpers ----------

    def _pick(self, key, options, **extra):
        """Pick a random reply, but never the same one twice in a row."""
        choices = [o for o in options if o != self.last_said.get(key)] or options
        template = random.choice(choices)
        self.last_said[key] = template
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
