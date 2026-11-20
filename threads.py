"""
threads.py - the things in YOUR life that Eidith keeps track of during a conversation.

A "thread" is one thing you told her about:
    your sister        (a person: "she", "her")
    your physics exam  (an event: when = "tomorrow", feeling = "nervous")
    your phone         (a thing: "it", feeling = "broken")

With threads, she can:
1. join messages that continue the last one:
       "i have an exam" -> "tomorrow" -> "in physics"
   ("tomorrow" alone means nothing; after an exam it's WHEN the exam is)
2. know who "she" / "he" / "it" is:
       "my sister took my charger" -> "she's so annoying"  = my sister is so annoying
3. make an assumption, out loud, instead of asking "did you mean...?":
       "i'm so nervous" -> "Nervous about your physics exam?"
   and switch if you correct her ("no, about my trip")
4. follow up later: "By the way, are you ready for your physics exam?",
   and on your next visit: "Did your physics exam go okay?"

Everything here is simple rules (regular expressions) + the conversation so far:
easy to explain, and it never makes up a thread you didn't mention.
"""
import re
from dataclasses import asdict, dataclass, field

PEOPLE = {
    # who -> how you refer to them
    "sister": "she", "mom": "she", "mother": "she", "mum": "she", "grandma": "she", "grandmother": "she",
    "aunt": "she", "daughter": "she", "girlfriend": "she", "wife": "she", "niece": "she",
    "brother": "he", "dad": "he", "father": "he", "grandpa": "he", "grandfather": "he", "uncle": "he",
    "son": "he", "boyfriend": "he", "husband": "he", "nephew": "he",
    "best friend": "they", "friend": "they", "teacher": "they", "boss": "they", "cousin": "they",
    "classmate": "they", "roommate": "they", "neighbor": "they", "coach": "they", "professor": "they",
    "doctor": "they", "parents": "they", "friends": "they", "family": "they", "team": "they",
    "dog": "pet", "cat": "pet", "puppy": "pet", "kitten": "pet", "bird": "pet", "hamster": "pet", "rabbit": "pet",
}
THINGS = ["phone", "laptop", "computer", "car", "bike", "watch", "headphones", "console", "tablet", "house",
          "room", "keyboard", "charger", "camera", "tv", "game", "book", "bag", "wallet", "keys", "shoes"]
EVENTS = ["exam", "test", "quiz", "presentation", "project", "assignment", "interview", "finals", "midterm",
          "midterms", "trip", "vacation", "holiday", "match", "party", "wedding", "birthday", "appointment",
          "flight", "concert", "surgery", "meeting", "competition", "tournament", "race", "recital", "show",
          "homework", "essay", "deadline", "game", "graduation", "engagement", "operation", "audition", "exam results",
          "results", "date", "performance", "speech", "defense", "driving test", "demo", "discussion", "exhibition"]
# Celebrations: news about these is happy ("my sister is getting married" -> wedding)
CELEBRATIONS = {"wedding", "birthday", "graduation", "engagement", "party", "trip", "vacation", "holiday", "concert"}
EVENT_WORDS = [(re.compile(r"\b(?:getting|get|got) married\b"), "wedding"), (re.compile(r"\b(?:getting|got) engaged\b"), "engagement"),
               (re.compile(r"\bgraduat(?:e|es|ing)\b"), "graduation")]
SUBJECTS = ["math", "maths", "physics", "chemistry", "biology", "history", "english", "arabic", "science",
            "geography", "programming", "python", "computer science", "art", "music", "french", "statistics",
            "calculus", "economics", "football", "basketball", "driving"]
NOT_A_SUBJECT = {"big", "an", "a", "the", "my", "next", "this", "that", "important", "hard", "huge", "new",
                 "first", "last", "final", "little", "small", "easy", "real", "stupid", "whole"}
WEEKDAYS = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
WHEN = re.compile(
    rf"\b(today|tonight|tomorrow|yesterday|later|soon|this (?:morning|afternoon|evening|weekend|week|month)|"
    rf"next (?:week|month|year|weekend|{WEEKDAYS})|last (?:week|night|month|{WEEKDAYS})|"
    rf"on {WEEKDAYS}|{WEEKDAYS}|in (?:a|an|one|two|three|four|five|a few|\d+) (?:minutes?|hours?|days?|weeks?|months?))\b",
    re.IGNORECASE)
SOON = re.compile(r"\b(?:today|tonight|tomorrow|in (?:a|an|one|two|a few|\d+) (?:minutes?|hours?)|later|soon)\b",
                  re.IGNORECASE)
# How things are going, in words she can repeat ("is your sister still being annoying?")
DESCRIPTIONS = ["annoying", "mean", "rude", "sick", "sad", "upset", "mad", "angry", "nice", "kind", "funny",
                "broken", "broke", "cracked", "lost", "stolen", "dead", "slow", "nervous", "scared", "excited",
                "stressed", "worried", "happy", "hard", "difficult", "easy", "fun", "boring", "great", "amazing"]
BAD = {"annoying", "mean", "rude", "sick", "sad", "upset", "mad", "angry", "broken", "broke", "cracked", "lost",
       "stolen", "dead", "slow", "hard", "difficult", "boring", "nervous", "scared", "stressed", "worried"}
GOOD = {"nice", "kind", "funny", "happy", "easy", "fun", "great", "amazing", "excited"}
# Feelings about something coming up ("i'm so nervous") -> which thread it's probably about
FEELING_WORDS = {
    "nervous": "worried", "scared": "worried", "worried": "worried", "anxious": "worried", "stressed": "worried",
    "afraid": "worried", "terrified": "worried", "freaking out": "worried",
    "excited": "excited", "can't wait": "excited", "cant wait": "excited", "pumped": "excited", "hyped": "excited",
    "sad": "upset", "upset": "upset", "angry": "upset", "mad": "upset", "annoyed": "upset", "frustrated": "upset",
    "hurt": "upset", "disappointed": "upset",
}
FEELING = re.compile(r"\b(" + "|".join(sorted(FEELING_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
# A feeling WITH its reason is not an assumption to make ("i'm nervous because of the dark")
HAS_REASON = re.compile(r"\b(?:because|cause|since|about|for|of|that|when)\b", re.IGNORECASE)


@dataclass
class Thread:
    kind: str                     # "person", "pet", "event" or "thing"
    name: str                     # "sister", "physics exam", "phone"
    pronoun: str = "it"           # "she", "he", "they", "pet" (he/she/it) or "it"
    details: dict = field(default_factory=dict)    # {"when": "tomorrow", "subject": "physics", "with": "my friends"}
    description: str = None       # "annoying", "broken", "nervous"...
    mood: int = 0                 # -1 bad, 0 neutral, +1 good
    turn: int = 0                 # when it last came up
    asked: bool = False           # has she followed up on it already?
    done: bool = False            # finished ("i passed!")
    outcome: str = None           # "good" / "bad": how it went ("it didn't go well")

    @property
    def label(self):
        owner = self.details.get("of")                     # "your sister's wedding"
        return f"your {owner}'s {self.name}" if owner else "your " + self.name

    def matches(self, pronoun):
        """Can this pronoun ("she", "it"...) mean this thread?"""
        pronoun = pronoun.lower()
        if pronoun in ("she", "her", "hers", "she's"):
            return self.pronoun in ("she", "they", "pet")
        if pronoun in ("he", "him", "his", "he's"):
            return self.pronoun in ("he", "they", "pet")
        if pronoun in ("they", "them", "their", "they're"):
            return self.pronoun == "they"
        return self.pronoun in ("it", "pet")               # it, its, it's

    def to_dict(self):
        return asdict(self)


def _find(text, words):
    """'my new phone broke' + THINGS -> 'phone' (longest names first)."""
    for word in sorted(words, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}s?\b", text, re.IGNORECASE):
            return word
    return None


class Life:
    """All the threads of the current conversation (+ the ones saved from last visit)."""

    def __init__(self, saved=None):
        self.threads = [Thread(**t) for t in (saved or [])]
        for thread in self.threads:
            thread.turn, thread.asked = -100, False      # from last time: not "recent"

    # ---------- Noticing threads ----------

    def notice(self, text, turn, mood=0):
        """Find people / events / things in a message. Returns the threads it touched."""
        touched = []
        lower = text.lower()
        # "you're my girlfriend now" / "be my best friend": about Eidith, not someone in your life
        lower = re.sub(r"\b(?:you'?re|youre|ur|you are|u r|be|will you be|you'?ll be) (?:like )?my \w+(?: \w+)?", " ", lower)
        for person in sorted(PEOPLE, key=len, reverse=True):
            if re.search(rf"\bmy {person}\b", lower) or re.search(rf"\b(?:with|to|and) my {person}\b", lower):
                touched.append(self._get("pet" if PEOPLE[person] == "pet" else "person", person, PEOPLE[person]))
                break
        thing = _find(lower, THINGS)
        if thing and re.search(rf"\bmy (?:new |old )?{thing}", lower):
            touched.append(self._get("thing", thing, "it"))
        event = self._event_in(lower)
        if event:
            thread = self._get("event", event, "it", similar=True)
            people = [t for t in touched if t.kind == "person"]
            if people and not re.search(rf"\bmy {re.escape(event.split()[-1])}", lower):
                thread.details["of"] = people[0].name           # "my sister is getting married" -> her wedding
            touched.append(thread)
        for thread in touched:
            thread.turn = turn
            thread.done = False
            when = WHEN.search(lower)
            if when and thread.kind == "event":
                thread.details["when"] = when.group(1).lower()
            description = _find(lower, DESCRIPTIONS)
            if description:
                thread.description = description
                thread.mood = -1 if description in BAD else 1 if description in GOOD else thread.mood
            elif mood:
                thread.mood = mood
        return touched

    def _event_in(self, lower):
        for pattern, name in EVENT_WORDS:                # "getting married" -> "wedding"
            if pattern.search(lower):
                return name
        match = re.search(r"\b(?:my|an?|the|our)\s+((?:[a-z]+\s)?(?:" + "|".join(EVENTS) + r"))s?\b", lower)
        if not match:
            return None
        words = match.group(1).split()
        if len(words) == 2 and (words[0] in NOT_A_SUBJECT or words[0] in PEOPLE or words[0] in THINGS):
            words = words[1:]
        return " ".join(words)

    def _get(self, kind, name, pronoun, similar=False):
        """The existing thread for this ("physics exam" is the same as "exam"), or a new one."""
        for thread in self.threads:
            if thread.kind == kind and (thread.name == name or
                                        similar and name.split()[-1] == thread.name.split()[-1]):
                if len(name) > len(thread.name):
                    thread.name = name                    # "exam" -> "physics exam"
                return thread
        thread = Thread(kind, name, pronoun)
        self.threads.append(thread)
        return thread

    def recent(self, turn, within=6, kinds=None, open_only=True):
        """The thread that came up most recently (within the last few messages)."""
        found = [t for t in self.threads if turn - t.turn <= within and (not kinds or t.kind in kinds)
                 and not (open_only and t.done)]
        return max(found, key=lambda t: t.turn) if found else None

    # ---------- 1. Messages that continue the last one ----------

    def continue_last(self, text, turn):
        """'tomorrow' / 'in physics' / 'with my friends' right after a thread came up.
        Returns (thread, what, value) or None."""
        last = self.recent(turn, within=1)
        words = text.strip(" .!?").lower().split()
        if not last or not 1 <= len(words) <= 6:
            return None
        lower = " ".join(words)
        lower = re.sub(r"^(?:and|it's|its|it is|it was|uh|um|probably|maybe|i think)\s+", "", lower)
        when = WHEN.fullmatch(lower) or WHEN.match(lower) and len(words) <= 4
        if when and last.kind == "event":
            last.details["when"] = WHEN.match(lower).group(1)
            last.turn = turn                   # still talking about it: "tomorrow" -> "in physics" -> ...
            return last, "when", last.details["when"]
        subject = re.fullmatch(r"(?:in |for |about |it's |its )?(" + "|".join(SUBJECTS) + r")(?: class| exam| test)?",
                               lower)
        if subject and last.kind == "event":
            topic = subject.group(1)
            if topic not in last.name:
                last.name = f"{topic} {last.name.split()[-1]}"      # "exam" -> "physics exam"
            last.details["subject"] = topic
            last.turn = turn
            return last, "subject", topic
        company = re.fullmatch(r"with (my )?([a-z ]+)", lower)
        if company and last.kind == "event":
            who = ("your " if company.group(1) else "") + company.group(2)
            last.details["with"] = who
            last.turn = turn
            return last, "with", who
        return None

    # ---------- 2. she / he / it ----------

    def resolve(self, text, turn):
        """'she's so annoying' -> ('my sister is so annoying', the sister thread).
        Only right after the thread came up, and only if exactly one thread fits."""
        match = re.search(r"\b(she's|she is|he's|he is|it's|it is|they're|they are|she|he|her|him|it|they|them)\b",
                          text, re.IGNORECASE)
        if not match:
            return text, None
        pronoun = match.group(1).lower().split("'")[0].split()[0]
        within = 2 if pronoun in ("it", "they", "them") else 4
        fits = [t for t in self.threads if turn - t.turn <= within and t.matches(pronoun)]
        if not fits:
            return text, None
        latest = max(t.turn for t in fits)
        fits = [t for t in fits if t.turn == latest]
        if len(fits) != 1:
            return text, None                             # two possible meanings: don't guess
        thread = fits[0]
        word = match.group(1).lower()
        name = "my " + thread.name
        if " " in word or "'" in word:                    # "she's" / "she is" -> "my sister is"
            plural = word.startswith("they")
            replacement = name + (" are" if plural else " is")
        elif word in ("her", "him", "them") and match.start() > 0:
            replacement = name                            # "i miss her" -> "i miss my sister"
        else:
            replacement = name
        return text[:match.start()] + replacement + text[match.end():], thread

    # ---------- 3. Assumptions ----------

    def assume(self, text, turn):
        """'i'm so nervous' -> (thread, 'worried'): what the feeling is probably about.
        None if the message already says why, or nothing fits."""
        match = FEELING.search(text)
        if not match or HAS_REASON.search(text[match.end():]):
            return None
        feeling = FEELING_WORDS[match.group(1).lower()]
        kinds = ("event",) if feeling in ("worried", "excited") else ("person", "pet", "thing", "event")
        thread = self.recent(turn, within=8, kinds=kinds)
        if feeling == "upset" and thread and thread.mood > 0:
            return None                                   # upset about something that's going well? don't guess
        return (thread, feeling) if thread else None

    # ---------- 4. Following up ----------

    def follow_up(self, turn, every=5):
        """An open thread worth asking about again, a few messages after it came up."""
        candidates = [t for t in self.threads if not t.asked and not t.done and 4 <= turn - t.turn <= 30
                      and (t.kind == "event" or t.mood != 0)]
        return max(candidates, key=lambda t: t.turn) if candidates else None

    def for_next_visit(self):
        """Open threads worth asking about next time (events, and things that were going badly)."""
        keep = [t for t in self.threads if not t.done and (t.kind == "event" or t.mood < 0 and t.description)]
        return [t.to_dict() for t in sorted(keep, key=lambda t: -t.turn)[:5]]
