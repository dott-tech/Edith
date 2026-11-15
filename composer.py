"""
composer.py - Eidith builds her own sentences from parts.

Instead of only picking a finished reply, Eidith can assemble one:

    [opener]  +  [the answer]  +  [callback]  +  [follow-up question]
    "Aw."        "Family stuff     "Is your exam    "Do you have any
                  can be hard."     stressing you    brothers or
                                    out too?"        sisters?"

- OPENER: matches your mood, read from your words (positive/negative),
  like "Ooh!", "Aw.", "Oh no." Only if the answer doesn't already start
  with one.
- CALLBACK: brings back something she remembers about you, once per
  conversation ("Still a kunafa fan?").
- FOLLOW-UP QUESTION: keeps the conversation going on the same topic, so
  she doesn't just answer and stop.
- REACTION: for things she doesn't understand at all, she builds a safe,
  mood-matching reaction instead of "I didn't get that":
  "i lost my keys" -> "Oh no. That sounds rough. What happened?"

Every part comes from data/intents.json, so the words are yours to edit.
How often each part is used is set in config.py.
"""
import random
import re

import joblib

import config
from features import MeaningFeatures

STARTS_WITH_REACTION = re.compile(r"^(?:oh|aw|wow|ooh|yay|yes|hey|hmm|okay|haha|nice|whoa|ugh|uh|no way)\b",
                                  re.IGNORECASE)


# Intents that already tell the mood
INTENT_MOOD = {"mood_good": "positive", "good_news": "positive", "mood_bad": "negative"}

class Composer:
    def __init__(self, lines, intents):
        self.lines = lines
        self.intents = intents
        self.mood = MeaningFeatures().fit([])
        # The mood classifier trained on 40,000 labeled situations (tools/train_emotions.py)
        self.emotions = joblib.load(config.EMOTION_MODEL_FILE) if config.EMOTION_MODEL_FILE.exists() else None
        self.used_callbacks = set()      # each callback only once per conversation

    def new_conversation(self):
        self.used_callbacks = set()

    def feeling(self, text):
        """'positive', 'negative' or 'neutral'. Uses the trained mood classifier, but only
        commits to a mood when it's clearly sure: a neutral reaction is never wrong,
        a happy one to sad news is. Without the model, falls back to the word lists."""
        if self.emotions is not None:
            probabilities = self.emotions.predict_proba([text])[0]
            best = probabilities.argmax()
            mood = self.emotions.classes_[best]
            return mood if probabilities[best] >= config.MOOD_CONFIDENCE[mood] else "neutral"
        positive, negative = self.mood._score(text)
        if negative > positive:
            return "negative"
        return "positive" if positive > negative else "neutral"

    def build(self, answer, intent, text, user, mentions, say):
        """Wrap an answer with an opener, a callback and a follow-up question.
        `say(key, **values)` picks a line from intents.json (Brain.say_line)."""
        parts = []
        if random.random() < config.OPENER_CHANCE and not STARTS_WITH_REACTION.match(answer):
            # "not bad" sounds negative to the mood model, but mood_good means good:
            # the intent's own mood wins, so it's never "Oh no. Great!"
            opener = say("opener_" + INTENT_MOOD.get(intent, self.feeling(text)))
            if opener.endswith(",") and not answer.startswith("I "):
                answer = answer[0].lower() + answer[1:]     # "Hmm, tell me..." not "Hmm, Tell me..."
            parts.append(opener)
        parts.append(answer)
        callback = self._callback(intent, user, mentions, say)
        if callback:
            parts.append(callback)
        elif "?" not in answer and random.random() < config.QUESTION_CHANCE:
            questions = [q for q in self.intents.get(intent, {}).get("questions", [])
                         if not self._already_known(q, user)]
            if questions:
                parts.append(random.choice(questions))
        return " ".join(parts)

    @staticmethod
    def _already_known(question, user):
        """Don't ask 'What's your favorite food?' when she already knows it."""
        facts = (user or {}).get("facts", {})
        return any(key in question.lower() for key in facts)

    def _callback(self, intent, user, mentions, say):
        """Bring back something she remembers, if it fits this topic."""
        if not user or random.random() >= config.CALLBACK_CHANCE:
            return None
        facts = user.get("facts", {})
        options = []
        if intent == "food" and "favorite food" in facts:
            options.append(("food", say("callback_food", value=facts["favorite food"])))
        if intent in ("bored", "video_games") and "hobby" in facts:
            options.append(("hobby", say("callback_hobby", value=facts["hobby"])))
        if intent in ("mood_bad", "school_life") and mentions.get("event"):
            options.append(("event", say("callback_event", event=mentions["event"])))
        if intent == "sports" and "favorite team" in facts:
            options.append(("team", say("callback_team", value=facts["favorite team"])))
        options = [(key, line) for key, line in options if key not in self.used_callbacks]
        if not options:
            return None
        key, line = random.choice(options)
        self.used_callbacks.add(key)
        return line

    def react(self, text, say):
        """A safe, mood-matching reaction to something she didn't understand."""
        return say("react_" + self.feeling(text))
