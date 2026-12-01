"""
context.py - Edith's memory of the CURRENT conversation ("dialogue state").

memory.py remembers people across visits (name, favorites...). This file
tracks what's happening right now, so Edith can follow the path of the
conversation:

- turns:    the last few messages and replies
- topic:    what we're talking about (the last "real" intent, ignoring small
            reactions like "ok", "haha", "thanks")
- mentions: things you brought up this conversation, e.g. "your physics exam"
- subject:  the encyclopedia article we're talking about, so "how big is it?"
            and "tell me more" know what "it" is. Forgotten after a few
            messages about other things (config.SUBJECT_TURNS).

That's how "tell me more" knows WHAT to tell more about, how "wish me luck"
becomes "Good luck on your exam!", and how Edith can say goodbye with
"Good luck on your exam!" or ask on your next visit "How did your exam go?".
"""
import re
from dataclasses import dataclass, field

import config
from threads import Life

# Replies to these don't change the topic: they're reactions or conversation moves
NOT_A_TOPIC = {"yes", "no", "acknowledge", "laugh", "thanks", "tell_more", "why_question", "repeat",
               "me_too", "what_about_you", "confused", "compliment", "sorry", "test_me", "change_topic"}

# "i have a physics exam tomorrow" -> "physics exam"
EVENT = re.compile(r"\b(?:my|an?|the)?\s*((?:[a-z]+\s)?(?:exam|test|quiz|presentation|project|assignment|interview|finals?|midterms?))\b",
                   re.IGNORECASE)
NOT_A_SUBJECT = {"big", "an", "a", "the", "my", "next", "this", "that", "important", "hard", "huge", "job", "group"}


@dataclass
class Conversation:
    turns: list = field(default_factory=list)      # (what you said, intent, what Edith said)
    topic: str = None                               # current topic (an intent name)
    mentions: dict = field(default_factory=dict)    # e.g. {"event": "physics exam", "mood": "tired"}
    subject: object = None                          # encyclopedia Article we're talking about
    other_subject: object = None                    # the article before that ("which one is bigger?")
    newest_subject: object = None                   # (to notice when the subject changes)
    subject_age: int = 0                            # messages since we last talked about it
    last_question: str = None                       # "how big is it?" -> reused for "what about mars?"
    life: Life = field(default_factory=Life)        # people, events, things in YOUR life (threads.py)
    last_follow_up: int = 0                         # when she last brought an old thread back up

    def add(self, text, intent, reply):
        """Remember one exchange, and update the topic and mentions."""
        self.turns = (self.turns + [(text, intent, reply)])[-10:]   # keep the last 10
        if self.subject is not None and (self.newest_subject is None or self.subject.title != self.newest_subject.title):
            self.other_subject, self.newest_subject = self.newest_subject, self.subject
        main_intent = intent.split(" + ")[-1]
        if main_intent not in NOT_A_TOPIC and main_intent not in ("fallback", "asking"):
            self.topic = main_intent
        self._notice(text, main_intent)
        if main_intent in ("encyclopedia", "tell_more", "knowledge"):
            self.subject_age = 0
        else:
            self.subject_age += 1
            if self.subject_age > config.SUBJECT_TURNS:     # we've moved on
                self.subject, self.last_question = None, None
                self.other_subject = self.newest_subject = None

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
