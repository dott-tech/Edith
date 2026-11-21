"""
user_profile.py - getting to know you over time (a long-term companion).

memory.py stores each person. This file fills in a PROFILE from every message,
with simple rules (no guessing beyond what you actually said):

    likes / dislikes   "i love football", "i hate math", "pizza is my favorite"
    people             "my sister sara", "my friend ali is funny"
    about you          "i'm a student", "i study engineering", "i'm from najaf", "i'm 20"
    goals              "i want to be a doctor", "my dream is to visit japan"
    dates              "my birthday is in march"
    topics             what you talk about most (counted over all your visits)
    moods              how you've been feeling, visit after visit
    style              how you talk: short or long messages, lots of jokes, lots of questions

She uses it to remember you ("what do you know about me?"), to bring things back
("How's the oud practice going?"), and the more you talk, the better it gets.
Everything stays on this computer, in data/memory.json. "Forget me" deletes it.
"""
import random
import re
from collections import Counter
from datetime import date

LIKE = re.compile(r"\bi (?:really |absolutely |kinda |kind of )?(?:love|like|enjoy|adore|am into|'m into|m into)\s+"
                  r"(?!you\b|it\b|that\b|this\b|them\b|him\b|her\b|to\b)([a-z0-9' -]{2,40}?)(?=[.,!?]|\s+(?:and|but|because|so|too|a lot|so much)\b|$)",
                  re.IGNORECASE)
FAVORITE_IS = re.compile(r"\b([a-z0-9' -]{2,30}?) is my (?:favou?rite|fave)\b", re.IGNORECASE)
DISLIKE = re.compile(r"\bi (?:really |absolutely |kinda |kind of )?(?:hate|dislike|can'?t stand|"
                     r"(?:don'?t|do not) (?:really |even |actually )?(?:like|love|enjoy|care about)|"
                     r"(?:'?m|am) (?:not|no longer) (?:really )?into|stopped liking)\s+"
                     r"(?!you\b|it\b|that\b|this\b|them\b|him\b|her\b|when\b)([a-z0-9' -]{2,40}?)(?=[.,!?]|\s+(?:and|but|because|so|honestly)\b|$)",
                     re.IGNORECASE)
PERSON = re.compile(r"\bmy (best friend|friend|sister|brother|mom|mother|dad|father|cousin|uncle|aunt|grandma|grandpa|"
                    r"grandmother|grandfather|wife|husband|girlfriend|boyfriend|son|daughter|teacher|boss|roommate|classmate|"
                    r"professor|cat|dog)(?:'s name is| is called| is named|,| called| named)?\s+([A-Z][a-z]+|[a-z]{3,})\b")
NOT_A_NAME = {"is", "was", "and", "but", "the", "has", "had", "got", "says", "said", "just", "will", "can", "who", "lives",
              "loves", "likes", "hates", "took", "gave", "made", "wants", "thinks", "always", "never", "really", "too", "also",
              "came", "went", "told", "keeps", "doesn't", "didn't", "isn't", "wasn't", "from", "in", "at", "for", "with", "to",
              # "a fight with my brother last night" is not a brother named Last (real chat)
              "last", "yesterday", "today", "tonight", "tomorrow", "again", "this", "that", "every", "here", "there", "now",
              "then", "on", "about", "because", "so", "home", "back", "out", "over", "won", "lost", "did", "does", "got",
              "after", "before", "when", "while", "since", "still", "even", "only", "all", "both", "some", "any", "and",
              "or", "not", "never", "sometimes", "usually", "who's", "is", "are", "were", "be", "being", "been", "has",
              "won't", "can't", "cannot", "might", "should", "would", "could", "must", "maybe", "probably", "literally",
              # "my girlfriend broke up with me" is not a girlfriend named Broke (real chat)
              "broke", "left", "died", "passed", "cheated", "hit", "yells", "yelled", "kicked", "dumped", "ghosted", "doesnt",
              "didnt", "isnt", "wasnt", "wont", "cant", "wants", "needs", "knows", "feels", "lied", "forgot", "ignores"}
ABOUT = [
    ("job", re.compile(r"\bi(?:'m| am) an? (student|engineer|doctor|teacher|nurse|programmer|developer|designer|artist|"
                       r"chef|lawyer|pharmacist|dentist|architect|freelancer|intern|writer|musician)\b", re.IGNORECASE)),
    ("job", re.compile(r"\bi work (?:as an? |at |in )([a-z0-9' -]{2,30}?)(?=[.,!?]|$)", re.IGNORECASE)),
    ("study", re.compile(r"\bi(?:'m|m| am)? (?:study|studying|major in)\s+([a-z' -]{3,30}?)(?=[.,!?]|\s+at\b|$)", re.IGNORECASE)),
    ("study", re.compile(r"\bmy major is\s+([a-z' -]{3,30}?)(?=[.,!?]|$)", re.IGNORECASE)),
    ("from", re.compile(r"\bi(?:'m| am) from\s+([a-z' -]{3,25}?)(?=[.,!?]|$)", re.IGNORECASE)),
    ("lives in", re.compile(r"\bi live in\s+([a-z' -]{3,25}?)(?=[.,!?]|$)", re.IGNORECASE)),
    ("age", re.compile(r"\b(?:i'm|i am|im) (\d{1,2})(?: years old)?\b", re.IGNORECASE)),   # ("im 20" typed fast)
    ("birthday", re.compile(r"\bmy birthday is (?:on |in )?([a-z0-9 ]{3,20}?)(?=[.,!?]|$)", re.IGNORECASE)),
    ("university", re.compile(r"\b(?:go to|study at|am at|'m at|at)\s+((?:the )?university of [a-z]+|[a-z]+ university)\b", re.IGNORECASE)),
]
GOAL = re.compile(r"\b(?:i want to be(?:come)?|i wanna be|my dream is to|my goal is to|one day i(?:'ll| will)|i hope to|i plan to)\s+"
                  r"([a-z0-9' -]{3,40}?)(?=[.,!?]|\s+(?:one day|someday|but|because)\b|$)", re.IGNORECASE)
JOKING = re.compile(r"\b(?:lol|lmao|haha+|hehe|rofl|xd|jk)\b|😂|🤣", re.IGNORECASE)
NOT_INTERESTING = {"it", "that", "this", "you", "me", "to", "the", "a", "so", "too", "them", "him", "her", "talking to you"}
# Topics worth counting as interests (intent names from intents.json)
TOPIC_NAMES = {"sports": "sports", "video_games": "video games", "music": "music", "movies_tv": "movies and TV", "tech": "tech",
               "books": "books", "cars": "cars", "cooking": "cooking", "art": "art", "travel": "travel", "pets": "pets",
               "food": "food", "study": "studying", "school_life": "university life", "work": "work", "family": "family",
               "love_life": "love life", "dreams_future": "the future", "health": "health", "money_shopping": "money and shopping",
               "discussion": "big discussions", "encyclopedia": "learning new facts", "knowledge": "learning new facts",
               "joke": "jokes", "quiz": "quizzes", "riddle": "riddles"}


def _clean(value):
    value = re.sub(r"^(?:the|a|an|my|playing|to)\s+", "", value.strip(" .,!?'").lower())
    # "i like gaming now" -> "gaming" (a real chat later asked "what do you love most about gaming now?")
    value = re.sub(r"\s+(?:now|these days|lately|anymore|any more|nowadays|recently|right now|too|also|either)$", "", value)
    return value if value and value not in NOT_INTERESTING and len(value) <= 40 else None


class Profile:
    """Wraps the 'profile' part of one person's memory (a plain dict, saved in memory.json)."""

    def __init__(self, user):
        self.data = user.setdefault("profile", {})
        for key in ("likes", "dislikes", "people", "about", "goals", "topics", "moods", "style"):
            self.data.setdefault(key, {} if key in ("likes", "dislikes", "people", "about", "topics", "style") else [])

    def learn(self, text, intent=None, mood=None):
        """Learn from one message. Returns the list of new things learned (for 'I'll remember that')."""
        new = []
        lower = text.strip()
        for match in LIKE.finditer(lower):
            thing = _clean(match.group(1))
            if thing:
                new += self._count("likes", thing)
                self.data["dislikes"].pop(thing, None)
        for match in FAVORITE_IS.finditer(lower):
            thing = _clean(match.group(1))
            if thing:
                new += self._count("likes", thing)
        for match in DISLIKE.finditer(lower):
            thing = _clean(match.group(1))
            if thing:
                new += self._count("dislikes", thing)
                self.data["likes"].pop(thing, None)
        about_her = re.compile(r"\b(?:you'?re|youre|ur|you are|u r|be|will you be) (?:like )?my\b", re.IGNORECASE)
        for match in PERSON.finditer(about_her.sub(" ", text)):
            who, name = match.group(1).lower(), match.group(2)
            # "my friend ignored me" is not a friend named Ignored (real chat): a lowercase
            # word ending like a verb is never a name
            verb_like = name.islower() and name.endswith(("ed", "ing"))
            if name.lower() not in NOT_A_NAME and not verb_like:
                if self.data["people"].get(who) != name.capitalize():
                    new.append(f"your {who} {name.capitalize()}")
                self.data["people"][who] = name.capitalize()
        for key, pattern in ABOUT:
            match = pattern.search(lower)
            if match:
                value = _clean(match.group(1)) if key != "age" else match.group(1)
                if value and self.data["about"].get(key) != value:
                    self.data["about"][key] = value
                    new.append(f"{key}: {value}")
        for match in GOAL.finditer(lower):
            goal = match.group(1).strip(" .,!?'").lower()
            if re.search(r"\b(?:to be|be|become|wanna be)\s*$", lower[:match.start(1)]):
                goal = "be " + goal                       # "i want to be a doctor" -> "be a doctor"
            if goal and goal not in NOT_INTERESTING and goal not in self.data["goals"]:
                self.data["goals"] = (self.data["goals"] + [goal])[-8:]
                new.append(f"goal: {goal}")
        if intent in TOPIC_NAMES:
            topics = self.data["topics"]
            topics[TOPIC_NAMES[intent]] = topics.get(TOPIC_NAMES[intent], 0) + 1
        if mood in ("positive", "negative"):
            moods = self.data["moods"]
            today = date.today().isoformat()
            moods.append([today, mood])
            self.data["moods"] = moods[-40:]
        self._style(text)
        return new

    def _count(self, kind, thing):
        group = self.data[kind]
        is_new = thing not in group
        group[thing] = group.get(thing, 0) + 1
        return [thing] if is_new else []

    def _style(self, text):
        """How you talk: message length, jokes, questions (running counts)."""
        style = self.data["style"]
        style["messages"] = style.get("messages", 0) + 1
        style["words"] = style.get("words", 0) + len(text.split())
        style["jokes"] = style.get("jokes", 0) + bool(JOKING.search(text))
        style["questions"] = style.get("questions", 0) + text.strip().endswith("?")

    # ---------- Using what she knows ----------

    def top(self, kind, n=3):
        return [thing for thing, _ in Counter(self.data[kind]).most_common(n)]

    def style_notes(self):
        """'you like short messages', 'you joke a lot'... (only after enough messages)."""
        style = self.data["style"]
        count = style.get("messages", 0)
        if count < 15:
            return []
        notes = []
        average = style["words"] / count
        if average <= 4:
            notes.append("you keep your messages short and sweet")
        elif average >= 12:
            notes.append("you like to explain things in detail")
        if style["jokes"] / count >= 0.15:
            notes.append("you laugh and joke a lot")
        if style["questions"] / count >= 0.4:
            notes.append("you're super curious, you ask me tons of questions")
        return notes

    def mood_trend(self):
        """'good' / 'rough' / None: how the last few recorded moods went."""
        recent = [m for _, m in self.data["moods"][-8:]]
        if len(recent) < 4:
            return None
        good = recent.count("positive") / len(recent)
        return "good" if good >= 0.7 else "rough" if good <= 0.3 else None

    def summary_parts(self):
        """Everything she knows, as short phrases for 'what do you know about me?'."""
        parts = []
        about = self.data["about"]
        if about.get("job"):
            parts.append(f"you're a {about['job']}" if not about["job"].startswith(("at ", "in ")) else f"you work {about['job']}")
        if about.get("study"):
            parts.append(f"you study {about['study']}")
        if about.get("university"):
            uni = about["university"].title().replace("Of", "of")
            parts.append(f"you go to {'the ' if uni.startswith('University') else ''}{uni}")
        if about.get("from"):
            parts.append(f"you're from {about['from'].title()}")
        if about.get("lives in"):
            parts.append(f"you live in {about['lives in'].title()}")
        if about.get("age"):
            parts.append(f"you're {about['age']}")
        if about.get("birthday"):
            parts.append(f"your birthday is in {about['birthday']}")
        likes = self.top("likes", 4)
        if likes:
            parts.append("you like " + join(likes))
        dislikes = self.top("dislikes", 3)
        if dislikes:
            parts.append("you're not a fan of " + join(dislikes))
        people = [f"your {who} {name}" for who, name in self.data["people"].items()]
        if people:
            parts.append("you told me about " + join(people[:4]))
        if self.data["goals"]:
            parts.append("you want to " + join(self.data["goals"][-2:]))
        topics = [t for t in self.top("topics", 3) if self.data["topics"][t] >= 3]   # only real habits
        if topics:
            parts.append("we talk about " + join(topics) + " the most")
        parts += self.style_notes()
        return parts

    def callback(self, exclude=(), quiet=()):
        """Something to bring up again (a goal, a like, a person), or None.
        exclude: things already brought up in this conversation (never twice).
        quiet: topics you asked her to stop asking about ("stop it with the tech questions").
        Picks at random among your recent goals, top likes and people, so it isn't
        always your number one like (real chat: "tech" came up every 3 messages)."""
        options = [("goal", g) for g in self.data["goals"][-2:]] + [("like", "the " + x if x.startswith("new ") else x)     # "the new spiderman movie"
                                                                for x in self.top("likes", 4)]
        options += [("person", f"your {who} {name}") for who, name in list(self.data["people"].items())[:3]
                    if str(name).lower() not in NOT_A_NAME]          # ("your brother Last": saved before a fix)
        options = [(kind, value) for kind, value in options
                   if value not in exclude and not any(q in value.lower() for q in quiet)]
        return random.choice(options) if options else None


def join(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
