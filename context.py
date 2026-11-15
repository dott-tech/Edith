"""
context.py - Eidith's memory of the CURRENT conversation ("dialogue state").

memory.py remembers people across visits (name, favorites...). This file
tracks what's happening right now, so Eidith can follow the path of the
conversation:

- turns:    the last few messages and replies
- topic:    what we're talking about (the last "real" intent, ignoring small
            reactions like "ok", "haha", "thanks")
- mentions: things you brought up this conversation, e.g. "your physics exam"

That's how "tell me more" knows WHAT to tell more about, how "wish me luck"
becomes "Good luck on your exam!", and how Eidith can say goodbye with
"Good luck on your exam!" or ask on your next visit "How did your exam go?".
"""
import re
from dataclasses import dataclass, field

# Replies to these don't change the topic: they're reactions or conversation moves
NOT_A_TOPIC = {"yes", "no", "acknowledge", "laugh", "thanks", "tell_more", "why_question", "repeat",
               "me_too", "what_about_you", "confused", "compliment", "sorry", "test_me", "change_topic"}

# "i have a physics exam tomorrow" -> "physics exam"
EVENT = re.compile(r"\b(?:my|an?|the)?\s*((?:[a-z]+\s)?(?:exam|test|quiz|presentation|project|assignment|interview|finals?|midterms?))\b",
                   re.IGNORECASE)
NOT_A_SUBJECT = {"big", "an", "a", "the", "my", "next", "this", "that", "important", "hard", "huge", "job", "group"}


@dataclass
class Conversation:
    turns: list = field(default_factory=list)      # (what you said, intent, what Eidith said)
    topic: str = None                               # current topic (an intent name)
    mentions: dict = field(default_factory=dict)    # e.g. {"event": "physics exam", "mood": "tired"}

    def add(self, text, intent, reply):
        """Remember one exchange, and update the topic and mentions."""
        self.turns = (self.turns + [(text, intent, reply)])[-10:]   # keep the last 10
        main_intent = intent.split(" + ")[-1]
        if main_intent not in NOT_A_TOPIC and main_intent not in ("fallback", "asking"):
            self.topic = main_intent
        self._notice(text, main_intent)

    def _notice(self, text, intent):
        """Pick up things worth remembering for later in the conversation."""
        if intent in ("study", "work", "school_life", "mood_bad"):
            match = EVENT.search(text)
            if match:
                words = match.group(1).split()
                if len(words) == 2 and words[0] in NOT_A_SUBJECT:
                    words = words[1:]          # "big exam" -> "exam"
                self.mentions["event"] = " ".join(words)
        if intent == "good_news":
            self.mentions.pop("event", None)   # "i passed!" -> the exam is done
            self.mentions["good_news"] = True
        if intent == "mood_bad":
            self.mentions["mood_bad"] = True
        if intent == "mood_good":
            self.mentions.pop("mood_bad", None)

    def last_reply(self):
        return self.turns[-1][2] if self.turns else None
