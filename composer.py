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
import understanding
from features import MeaningFeatures

STARTS_WITH_REACTION = re.compile(r"^(?:oh|aw|wow|ooh|yay|yes|hey|hmm|okay|haha|nice|whoa|ugh|uh|no way)\b",
                                  re.IGNORECASE)


# Intents that already tell the mood
INTENT_MOOD = {"mood_good": "positive", "good_news": "positive", "mood_bad": "negative",
               "health": "negative", "lonely": "negative"}


def reply_group(intent, text):
    """Inside one intent, the "reply_groups" (intents.json) pick replies that fit THIS
    message: "how do i save money" gets the money replies of money_shopping, not the
    fashion ones. The first group whose "when" pattern matches wins; None = no group."""
    for group in intent.get("reply_groups", []):
        if re.search(group["when"], text, re.IGNORECASE):
            return group
    return None

# A plan, not something that happened: "maybe a dinner with my friends", "i'm gonna try"
PLAN = re.compile(r"\b(?:maybe|probably|gonna|going to|will|planning|plan to|might|want to|wanna|next|tomorrow|tonight|"
                  r"this weekend|soon|later)\b", re.IGNORECASE)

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
        """(cached: brain.py asks about the same message several times per turn)"""
        cache = self.__dict__.setdefault("_feelings", {})
        if text not in cache:
            if len(cache) > 200:
                cache.clear()
            cache[text] = self._feeling(text)
        return cache[text]

    def _feeling(self, text):
        """'positive', 'negative' or 'neutral'. A neutral reaction is never wrong; a happy
        one to sad news is. So:
        1. Mood WORDS first ("sad", "hard", "flu", "great"; with "not" flipping them):
           clear evidence, and you can see exactly why.
        2. No mood words: the trained mood classifier, but only when it's VERY sure
           (MOOD_MODEL_SURE). It learned from long stories, and on short sentences it
           was often confidently wrong ("i think i have the flu" = 91% positive).
        Measured on 851 sentences with a known mood: the opposite mood went from 25
        times to 5, and the right mood from 65% to 79%."""
        text = re.sub(r"\bpass(?:ed|ing) away\b", "died", text, flags=re.IGNORECASE)   # not "passed" an exam
        positive, negative = self.mood._score(text)
        if negative > positive:
            return "negative"
        if positive > negative:
            return "positive"
        if self.emotions is not None:
            probabilities = self.emotions.predict_proba([text])[0]
            best = probabilities.argmax()
            mood = self.emotions.classes_[best]
            if mood != "neutral" and probabilities[best] >= config.MOOD_MODEL_SURE:
                return mood
        return "neutral"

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
            group = reply_group(self.intents.get(intent, {}), text)
            pool = (group or {}).get("questions") or self.intents.get(intent, {}).get("questions", [])
            questions = [q for q in pool if not self._already_known(q, user)]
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

    def react(self, text, say, mood=None):
        """A safe, mood-matching reaction to something she didn't understand. Often she
        says your words back first ("Your exam didn't go well? Oh no."): it shows she
        listened, which a generic "Oh! What happened?" doesn't."""
        mood = mood or self.feeling(text)
        said = understanding.echo(text)
        likes = re.match(r"^\W*i (?:really |just )?(?:love|like|enjoy|adore)\b", understanding.FILLER_START.sub("", text),
                         re.IGNORECASE)
        if said and (likes or random.random() < config.ECHO_CHANCE):     # "i love software": always say it back
            return say("react_echo_" + mood, echo=said)
        if mood != "negative" and PLAN.search(text):
            return say("react_plan")      # "maybe a dinner with my friends": not "How did that happen?"
        return say("react_" + mood)
