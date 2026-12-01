"""
encyclopedia.py - Edith looks things up: Simple English Wikipedia + WordNet.

Built by tools/build_encyclopedia.py into models/encyclopedia.db (SQLite,
built into Python: works the same on the Raspberry Pi).

Three things it can do:
1. about("saturn")      -> the article about Saturn (or "which one?" for "mercury")
2. answer(article, "how big is it?") -> the sentence of the article that best
   answers the question. No AI writes the answer: she READS it from the article,
   so she never makes facts up. The sentence is chosen by:
   - shared words with the question ("eat" -> "Pandas eat bamboo")
   - clues for the kind of question: "when" wants a year, "how far" wants
     "distance" or "km", "how many people" wants "population"...
   - earlier sentences win ties (articles start with the important facts)
3. define("curious")    -> WordNet's meanings of the word

How a subject is found ("tell me about the planets"):
the exact title -> the singular ("planets" -> "planet") -> the title without
its "(...)" part -> a full-text search of the titles ("einstein" -> "Albert Einstein").
"""
import re
import sqlite3
import zlib
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

# What people say to ask about something. Group 1 = the subject.
ABOUT = re.compile(
    r"^(?:(?:hey|so|ok|okay|um|hmm|and|well|eidith|alright|cool|wow|nice|oh|interesting|great|awesome),?\s+)*"
    r"(?:can you |could you |would you |will you |please |pls |now )?"
    r"(?:tell me (?:something |a bit |a little |a little bit |some facts |more |everything )?about|"
    r"what do you know about|do you know (?:anything )?about|what can you tell me about|"
    r"explain|describe|teach me about|i want to (?:know|learn|hear) about|"
    r"give me (?:some )?(?:info|information|facts?) (?:on|about)|talk (?:to me )?about|let'?s talk about|"
    r"search(?: for)?|look up|have you heard (?:of|about)|"
    r"who (?:is|was|are|were)|what (?:is|are|was|were)|what'?s|whats|who'?s|whos|where is|where'?s)"
    r"\s+(.+?)\s*(?:,?\s*please|,?\s*pls)?[?.!]*$", re.IGNORECASE)
DEFINE = re.compile(
    r"^(?:what does|what do)\s+(?:the word\s+)?[\"']?([a-z' -]+?)[\"']?\s+mean\b|"
    r"^(?:can you )?define\s+(?:the word\s+)?[\"']?([a-z' -]+?)[\"']?[?.!]*$|"
    r"^(?:what(?:'s| is) )?(?:the )?meaning of\s+(?:the word\s+)?[\"']?([a-z' -]+?)[\"']?[?.!]*$", re.IGNORECASE)
# "what about mars?", "and jupiter?", "how about the sun"
WHAT_ABOUT = re.compile(r"^(?:(?:ok|okay|cool|wow|nice|oh|hmm|interesting|and|so),?\s+)*"
                        r"(?:what about|how about|what of|and)\s+(.+?)[?.!]*$", re.IGNORECASE)
# Not encyclopedia subjects on their own ("who is the best?")
NOT_SUBJECTS = {"best", "worst", "better", "wrong", "right", "cool", "fun", "funny", "nice", "happening", "point",
                "problem", "plan", "deal", "difference", "answer", "question", "thing", "reason", "matter"}

# A subject with these words is about the people talking, not an encyclopedia topic
# ("tell me about yourself", "what's your name", "what is it", "what's up")
PERSONAL = re.compile(r"\b(?:you|your|yours|yourself|u|ur|me|my|mine|myself|i|i'm|im|we|our|us|it|this|that|"
                      r"these|those|he|she|they|him|her|them|his|their|there|here|up|going on|wrong|"
                      r"happening|new|good|today|tonight|tomorrow|yesterday|now|next|the matter|so funny)\b",
                      re.IGNORECASE)
# "how big is IT?", "when was HE born?": a follow-up about the current subject
REFERS_BACK = re.compile(r"\b(?:it|its|it's|he|his|him|she|her|hers|they|their|them|there)\b", re.IGNORECASE)
TALKS_TO_HER = re.compile(r"\b(?:you|your|yours|yourself|u|ur|eidith)\b", re.IGNORECASE)

# Clues for the kind of question: (question pattern, what a good answer contains)
YEAR = r"\b(?:1[0-9]{3}|20[0-9]{2}|[0-9]{1,4} (?:BC|AD|BCE|CE))\b"
NUMBER = r"\d"
COUNT = r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|twelve|hundreds?|thousands?|millions?|billions?)\b"
CLUES = [
    (r"\bwhen\b|\bwhat year\b|\bhow long ago\b", YEAR),
    (r"\bborn\b|\bbirthday\b", r"\bborn\b"),
    (r"\bdie|\bdied\b|\bdeath\b", r"\bdied\b|\bdeath\b"),
    (r"\bhow (?:hot|cold|warm)\b|\btemperature\b", r"\b(?:temperature|degrees?|hot|cold|°C|°F|kelvin)\b"),
    (r"\bwhere\b", r"\b(?:in|on|near|located|lives?|found|from|capital|country|city)\b"),
    (r"\bhow (?:big|large|small|wide)\b|\bsize\b", r"\b(?:size|diameter|radius|wide|width|area|mass|large|largest|big|biggest|small)\b"),
    (r"\bhow far\b|\bdistance\b", r"\b(?:distance|far|away|km|kilomet\w*|miles?|light.years?)\b"),
    (r"\bhow (?:tall|high)\b|\bheight\b", r"\b(?:tall|height|high|met(?:er|re)s?|feet|ft)\b"),
    (r"\bhow old\b|\bage\b", r"\b(?:old|age|years|born|founded|built|formed)\b"),
    (r"\bhow (?:heavy|much does)\b|\bweigh", r"\b(?:weigh\w*|mass|kg|kilogram\w*|tons?|tonnes?|pounds?)\b"),
    (r"\bhow fast\b|\bspeed\b", r"\b(?:speed|fast|km/h|mph|per (?:hour|second))\b"),
    (r"\bcapital\b", r"\bcapital\b"),
    (r"\b(?:president|prime minister|king|queen|leader|ruler)\b", r"\b(?:president|prime minister|king|queen|leader|led|ruled|head of)\b"),               # "what's the capital of australia" -> "Its capital city is Canberra"
    (r"\bhow many people\b|\bpopulation\b", r"\b(?:population|people|inhabitants|lived)\b"),
    (r"\bhow many\b|\bhow much\b", COUNT),
    (r"\bwho (?:invented|discovered|found|created|made|wrote|built|founded|painted|designed)\b",
     r"\b(?:invent\w*|discover\w*|found\w*|creat\w*|made|wr[io]te\w*|built|paint\w*|design\w*|by)\b"),
    (r"\bwhat (?:does|do) (?:it|they|he|she) eat\b|\beat\b|\bfood\b", r"\b(?:eats?|food|feeds?|diet|hunts?)\b"),
    (r"\bwhy\b", r"\b(?:because|so that|since|reason|causes?|due to)\b"),
    # people: "did she have kids?", "who was her husband?", "what did she win?"
    (r"\b(?:kids?|children|child|sons?|daughters?)\b", r"\b(?:children|sons|daughters?|(?:a|one|his|her) son)\b"),
    (r"\b(?:husband|wife|married|marry)\b", r"\b(?:married|husband|wife)\b"),
    (r"\b(?:win|won|awards?|prizes?)\b", r"\b(?:won|win|[Pp]rizes?|awards?|awarded)\b"),
    # "what language do they speak in brazil", "what currency does japan use"
    (r"\blanguages?\b", r"\b(?:official|main|national) languages?\b"),
    (r"\b(?:currency|money)\b", r"\bcurrency\b"),
    (r"\bhow long (?:do|does|can) .+ live\b", r"\b(?:lifespan|life expectancy|live (?:for|up to|to|about|around)|years old)\b"),
    (r"\bwhat causes?\b", r"\bcaus(?:e|es|ed|ing)\b|\bbecause\b"),
    (r"\bused for\b", r"\bused (?:for|to|in|as)\b"),
    (r"\bhow deep\b", r"\b(?:deep|depth|deepest)\b"),
    # "can penguins fly?"
    (r"^\W*can (?!you\b|i\b|we\b|u\b)", r"\b(?:can|cannot|can't|able to|unable to|flightless)\b"),
    (r"\bwhat (?:is|are) (?:it|they) made of\b|\bmade of\b", r"\b(?:made|consists?|composed)\b"),
]
CLUES = [(re.compile(q, re.IGNORECASE), re.compile(a, re.IGNORECASE)) for q, a in CLUES]
# For sizes, a number is a bonus, but only together with a size word ("1,800 km/h" isn't a size)
MEASURE = re.compile(r"\bhow (?:big|large|small|wide|deep|far|tall|high|old|heavy|fast|long|hot|cold)\b", re.IGNORECASE)
QUESTION_FILLER = set("""what whats who whos where when why how which is are was were do does did can could will would
tell me about know please much many big far old tall long kind thing things one ones get got really
good bad nice cool fun interesting cute real true used
""".split()) | set(ENGLISH_STOP_WORDS)
# Some names people say differently from the article title
ALIASES = {"ww2": "world war ii", "wwii": "world war ii", "world war 2": "world war ii", "ww1": "world war i",
           "wwi": "world war i", "world war 1": "world war i", "usa": "united states", "the us": "united states",
           "us": "united states", "america": "united states", "uk": "united kingdom", "the uk": "united kingdom",
           "python": "python (programming language)", "the sun": "sun", "the moon": "moon",
           "earth": "earth", "the earth": "earth", "ai": "artificial intelligence", "nyc": "new york city",
           # Simple Wikipedia calls these differently (its redirects aren't in the dataset)
           "car": "automobile", "cars": "automobile", "tv": "television", "pc": "personal computer",
           "phones": "telephone", "phone": "telephone"}
# Movies, songs, bands...: only when you ask about one ("cars" is not "Cars (movie)")
MEDIA = re.compile(r"\((?:\d{4} )?(?:movie|film|album|song|band|tv series|television series|video game|book|novel|"
                   r"play|musical|magazine|newspaper|single|ep|comics?|manga|anime|show)\)$", re.IGNORECASE)
ASKS_FOR_MEDIA = re.compile(r"\b(?:movie|film|song|album|band|music|game|book|novel|show|series|musical)\b",
                            re.IGNORECASE)
ABBREVIATION = re.compile(r"\b(?:[A-Z]|Mr|Mrs|Ms|Dr|St|Jr|Sr|No|vs|etc|e\.g|i\.e|U\.S|U\.K|c|ca|approx|Mt)\.$")


# "when ...?" needs a date. A sentence without one can't be the answer.
ASKS_WHEN = re.compile(r"^\W*(?:(?:and|so|ok|okay)\W+)*(?:when\b|what year\b)", re.IGNORECASE)
HAS_DATE = re.compile(YEAR + r"|\b\d+(?:st|nd|rd|th) century\b|\b(?:January|February|March|April|June|July|August|"
                      r"September|October|November|December) \d|\b(?:years|centuries) ago\b|\b\d{1,4}s\b")
# "what CURRENCY does japan use": the subject is Japan, not the article "Currency"
ASKED_THINGS = {"currency", "language", "capital", "population", "animal", "national animal", "color", "colour", "food",
                "president", "symbol", "chemical symbol", "temperature", "name", "age", "size", "height", "weight", "year"}
# "when did it SINK" -> the article says "sank"
IRREGULAR = {"sink": "sank sunk", "begin": "began begun", "fall": "fell fallen", "win": "won", "build": "built",
             "die": "died death", "write": "wrote written", "fight": "fought", "lose": "lost", "become": "became",
             "grow": "grew grown", "make": "made", "leave": "left", "teach": "taught", "break": "broke broken"}

# "who invented the telephone": the answer must say WHO, not only be about telephones
WHO_DID = re.compile(r"^\W*(?:(?:so|and|ok|okay|do you know|tell me)\W+)*who (?:was it that |first )?"
                     r"(wrote|painted|invented|composed|directed|discovered|founded|designed|built|created) "
                     r"(?!you\b|u\b|me\b|this\b|that\b|your\b|my\b)([a-z0-9' .-]{2,40}?)\W*$", re.IGNORECASE)
DID_WORDS = {"wrote": r"wrote|written", "painted": r"painted", "invented": r"invented|patent(?:ed)?",
             "composed": r"composed|written", "directed": r"directed", "discovered": r"discovered",
             "founded": r"(?:co-?)?founded|established", "designed": r"designed", "built": r"built",
             "created": r"created|invented"}
# A name: "Alexander Graham Bell", "Leonardo da Vinci", "Homer"
A_NAME = r"[A-Z][\w.'\u2019-]+(?:,? (?:(?:and|da|de|van|von|der|al|Sir) )?[A-Z][\w.'\u2019-]+)*"
NOT_A_NAME = re.compile(r"^(?:The|A|An|It|Its|They|This|These|That|In|On|At|By|He|She|His|Her|When|While|After|Before|"
                        r"Most|Many|Some|People|Scientists|There|One|Modern|Early|Although|However)\b")
DATE = r"(?:(\d{1,2}) ([A-Z][a-z]+)|([A-Z][a-z]+) (\d{1,2})),? (\d{4})"
LIVED = re.compile(DATE + r"[^\d()]{1,12}?" + DATE)
MONTHS = ("January February March April May June July August September October November December").split()


# To compare two things, the sentence must really measure THAT: the right word AND the right unit
# ("29.53 days" isn't how big the Moon is, and "162 stories" can't be compared with meters)
NUM = r"\d[\d,.]*\s*(?:million |billion )?"
MEASURES = {
    "big": (r"\b(?:diameter|radius)\b", NUM + r"(?:km|kilomet(?:er|re)s?)\b"),
    "tall": (r"\b(?:tall|height|high)\b", NUM + r"(?:m|met(?:er|re)s?)\b"),
    "heavy": (r"\b(?:weigh\w*|mass)\b", NUM + r"(?:kg|kilograms?|tons?|tonnes?)\b"),
    "fast": (r"\b(?:speed|fast|run|fly)\b", NUM + r"(?:km/h|kilomet(?:er|re)s (?:per|an) hour)"),
    "hot": (r"\b(?:temperature|hot|cold)\b", NUM + r"(?:°\s?C|degrees Celsius)"),
    "old": (r"\b(?:born|founded|built|formed|completed|opened)\b", YEAR),
}


def measured(article, kind):
    """The first sentence that gives this measurement as a number, or None."""
    word, unit = MEASURES[kind]
    for sentence in article.sentences:
        if re.search(word, sentence) and re.search(unit, sentence) and not name_first(sentence, article.title):
            return speakable(sentence, keep_brackets=True)
    return None


def age_at_death(article):
    """The dates in the first sentences, "(14 March 1879 - 18 April 1955)" -> 76, or None."""
    for sentence in article.sentences[:2]:
        match = LIVED.search(sentence)
        if not match:
            continue
        dates = []
        for d1, m1, m2, d2, year in (match.groups()[:5], match.groups()[5:]):
            month = m1 or m2
            if month not in MONTHS:
                return None
            dates.append((int(year), MONTHS.index(month), int(d1 or d2)))
        (by, bm, bd), (dy, dm, dd) = dates
        age = dy - by - ((dm, dd) < (bm, bd))
        return age if 0 < age < 125 else None
    return None


@dataclass
class Article:
    title: str
    sentences: list                  # what she can say, in order
    told: int = 0                    # how many sentences she has said already
    words: int = 1                   # how many words of the question named it ("world war ii" = 3)
    used: set = field(default_factory=set)


def split_sentences(text):
    """Paragraphs -> sentences. Lines without an ending (headings, list items) are skipped."""
    sentences = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or not re.search(r"[.!?]\"?$", line):
            continue
        # a lost measurement leaves a double space: "a city about  south of Baghdad" ->
        # "a city south of Baghdad" (the rest of the sentence is still good)
        line = re.sub(r"\b(?:about|over|around|some|nearly|approximately|roughly|up to|almost)\s{2,}", "", line)
        line = re.sub(r"\s{2,}", " ", line)
        merged = []
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", line):
            if merged and ABBREVIATION.search(merged[-1]):     # "Dr. Smith" / "J. K. Rowling": not an end
                merged[-1] += " " + part
            else:
                merged.append(part)
        sentences += merged
    # skip broken leftovers of formulas and tables ("His famous equation is (E = energy,")
    return [s for s in sentences if 4 <= len(s.split()) <= 60 and s.count("(") == s.count(")") and "=" not in s
            and not s.startswith(("This article", "This page", "For other uses"))
            and not re.match(r"For (?:the|other|more)\b.*\bsee\b", s)
            # a number was lost ("diameter is .", "weigh over .", "between and ,")
            and not re.search(r"\b(?:is|are|was|were|of|about|by|than|over|under|around|weighs?|weighed|"
                              r"measures?|reach(?:es)?|to|from|between|and|up to|nearly|almost|approximately|"
                              r"roughly|at|in|per|some)\s+[.,;]", s)
            and not re.search(r"\b(?:is|are|was|of|about|by|than)\s*\.$", s)]


def speakable(sentence, keep_brackets=False):
    """Clean a sentence for speaking: no coordinates, no '( , transliterated Baghdād)'."""
    sentence = re.sub(r"\s*\d+°[^ ,.;)]*(?:\s+\d+°[^ ,.;)]*)*", "", sentence)          # 33°20′N 44°26′E
    def bracket(match):
        inside = match.group(1).strip(" ,;")
        if not keep_brackets or not inside or re.search(r"[^\x00-\x7f]|listen|pronounced|/", inside):
            return ""
        return f" ({inside})"
    sentence = re.sub(r"\s*\(([^()]*)\)", bracket, sentence)
    sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
    return re.sub(r"\s{2,}", " ", sentence).strip()


def shorter(sentence, most=35):
    """Too long to listen to? Stop at the end of a part ("..., which ...", "...; ...").
    Only for descriptions: in an answer, the cut part could be the answer."""
    if len(sentence.split()) <= most:
        return sentence
    ends = [m.start() for m in re.finditer(r"; |, (?:where|which|while|whereas|although|and (?:may|is|was|has|can)) ?\b", sentence)
            if 10 <= len(sentence[:m.start()].split()) <= most]
    return sentence[:ends[-1]].rstrip(" ,;") + "." if ends else sentence


def name_first(sentence, title):
    """Does the sentence start with a different person's name? ("Hans Albert was born...")"""
    match = re.match(r"([A-Z][a-z]+) ([A-Z][a-z]+)\b", sentence)
    return bool(match) and not {match.group(1), match.group(2)} <= set(re.findall(r"\w+", title))


def stems(words):
    return {w[:5] for w in words}


def content_words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in QUESTION_FILLER and len(w) > 1]


def singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if re.search(r"(?:ch|sh|x|ss|s)es$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


class Encyclopedia:
    """One encyclopedia file (Simple Wikipedia, or the full English Wikipedia)."""

    def __init__(self, path=None):
        path = path or config.ENCYCLOPEDIA_FILE
        self.ready = False
        if path.exists():
            # read-only: Edith never changes the encyclopedia
            self.db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
            try:
                tables = {row[0] for row in self.db.execute("SELECT name FROM sqlite_master")}
            except sqlite3.Error:                    # still being built (locked) or damaged: skip it
                return
            self.ready = "titles" in tables          # the search index is built last: the file is complete
            self.has_words = "words" in tables       # WordNet is only in the Simple Wikipedia file

    # ---------- Finding the article ----------

    def _rows(self, sql, *args):
        return self.db.execute(sql, args).fetchall()

    def _article(self, row_id):
        title, blob = self._rows("SELECT title, text FROM articles WHERE id=?", row_id)[0]
        return Article(title, split_sentences(zlib.decompress(blob).decode("utf-8")))

    def _choose(self, rows, hint):
        """Several articles with the same name ("Mercury (planet)", "Mercury (element)"):
        if the person's words point to one ("the planet mercury"), take it."""
        hint_stems = stems(content_words(hint))
        for row_id, title, *_ in rows:
            label = re.search(r"\((.*)\)$", title)
            if label and stems(content_words(label.group(1))) & hint_stems:
                return row_id
        return None

    def about(self, subject, hint=""):
        """Returns an Article, a list of choices ["Mercury (planet)", ...], or None."""
        if not self.ready:
            return None
        key = re.sub(r"[?.!,\"]+", "", subject.lower()).strip()
        key = re.sub(r"^(?:the|a|an|some|about)\s+", "", ALIASES.get(key, key))
        key = ALIASES.get(key, key)
        # "cars the movie" -> "cars", looking for a movie
        media = re.search(r"\s+(?:the\s+)?(movie|film|song|album|band|book|novel|game|show|series)$", key)
        if media:
            key, hint = key[:media.start()], f"{hint} {media.group(1)}"
        if not key or len(key.split()) > 6 or PERSONAL.search(key) or key in NOT_SUBJECTS:
            return None
        hint = f"{hint} {subject}"
        names = list(dict.fromkeys([key, " ".join(key.split()[:-1] + [singular(key.split()[-1])])]))
        exact = [self._rows("SELECT id, title, length, disambiguation FROM articles WHERE key=?", n) for n in names]
        if len(exact) > 1 and exact[1] and not exact[1][0][3] and \
                (not exact[0] or exact[0][0][3] or exact[1][0][2] > exact[0][0][2]):
            # "cats" -> "Cat", not "Cats (musical)"; "cars" -> "Car", not "Cars" (the Pixar movie):
            # the singular wins if it's the bigger (more important) article
            names = names[1:]
        for name in names:
            exact = self._rows("SELECT id, title, length, disambiguation FROM articles WHERE key=?", name)
            same_name = self._rows("SELECT id, title, length, disambiguation FROM articles "
                                   "WHERE base=? AND key!=? AND disambiguation=0 ORDER BY length DESC LIMIT 5",
                                   name, name)
            if exact and not exact[0][3]:
                big_rival = same_name and exact[0][2] < 2000 and same_name[0][2] > 2 * exact[0][2]
                if not big_rival:
                    return self._article(exact[0][0])
                same_name = exact + same_name
            if same_name and not ASKS_FOR_MEDIA.search(hint):
                same_name = [row for row in same_name if not MEDIA.search(row[1])]
            if same_name:
                picked = self._choose(same_name, hint)
                if picked:
                    return self._article(picked)
                if len(same_name) == 1:
                    return self._article(same_name[0][0])
                return [title for _, title, *_ in same_name[:4]]
        # Not the exact title: search the titles ("einstein" -> "Albert Einstein")
        words = re.findall(r"[a-z0-9]+", key)
        if not words or all(w in ENGLISH_STOP_WORDS for w in words):
            return None
        query = " ".join(f'"{w}"' for w in words)
        rows = self._rows("SELECT a.id, a.title, a.length FROM titles JOIN articles a ON a.id = titles.rowid "
                          "WHERE titles MATCH ? AND a.disambiguation=0 ORDER BY a.length DESC LIMIT 20", query)
        # the title must be mostly the words they said ("Albert Einstein" for "einstein",
        # not "List of awards won by Einstein's students")
        rows = [r for r in rows if len(re.findall(r"\w+", re.sub(r"\(.*\)", "", r[1]))) <= len(words) + 1]
        return self._article(rows[0][0]) if rows else None

    def find_in_question(self, question, limit=4):
        """'how far is the moon from earth?' -> articles for the subjects in it
        (the longest names first: "world war ii" before "war")."""
        if not self.ready:
            return []
        words = re.findall(r"[a-z0-9'-]+", question.lower())
        found = []
        for size in (4, 3, 2, 1):
            for i in range(len(words) - size + 1):
                if words[i] in QUESTION_FILLER or words[i + size - 1] in QUESTION_FILLER:
                    continue
                phrase = " ".join(words[i:i + size])
                phrase = ALIASES.get(phrase, phrase)
                rows = (self._rows("SELECT id, length FROM articles WHERE key IN (?, ?) AND disambiguation=0",
                                   phrase, singular(phrase))
                        or (size > 1 and self._rows(            # "harry potter" -> "Harry Potter (series)",
                            "SELECT id, length FROM articles WHERE base IN (?, ?) AND disambiguation=0",
                            phrase, singular(phrase))))          # but not "hot" -> "Hot (Mel B album)"
                if rows:
                    found.append((max(rows, key=lambda r: r[1])[0], size))
        if not found:                           # "pandas" -> "Giant panda" (title search, 1-2 word titles)
            for word in words:
                if word in QUESTION_FILLER or len(word) < 4:
                    continue
                rows = self._rows("SELECT a.id, a.title FROM titles JOIN articles a ON a.id = titles.rowid "
                                  "WHERE titles MATCH ? AND a.disambiguation=0 ORDER BY a.length DESC LIMIT 5",
                                  f'"{word}"')
                # (the search compares word stems: "used" found the game "Among Us")
                rows = [r for r in rows if len(re.findall(r"\w+", re.sub(r"\(.*\)", "", r[1]))) <= 2
                        and any(w.startswith(word[:4]) for w in re.findall(r"\w+", r[1].lower()))]
                if rows:
                    found.append((rows[0][0], 1))
        articles = []
        for row_id, size in dict(found[::-1]).items():         # each article once
            articles.append(self._article(row_id))
            articles[-1].words = size
        return sorted(articles, key=lambda a: -a.words)[:limit]

    def best_answer(self, question):
        """For a question that names its subject ("how big is jupiter?"):
        (article, sentence, score) with the best answer among the subjects in it.
        Longer names win ties ("world war ii" beats "end")."""
        best = (None, None, 0.0)
        # a word she has never seen ("who invented the ZORBLAX machine") means the question is
        # about something she doesn't know: the "Machine" article doesn't answer it
        from language import VOCAB
        unknown = [w for w in content_words(question) if w.isalpha() and w not in VOCAB]
        articles = self.find_in_question(question)
        named = [a for a in articles if a.title.lower() not in ASKED_THINGS]
        for article in named or articles:
            if any(w not in article.title.lower() for w in unknown):
                continue
            only_title = not content_words(re.sub(re.escape(article.title.lower()), " ", question.lower()))
            if only_title and article.sentences and not any(kind.search(question) for kind, _ in CLUES):
                # the question is only the title ("what is the capital of japan" -> the article
                # "Capital of Japan"): its first sentence is the answer
                sentence, score = speakable(article.sentences[0]), 1.2
            else:
                sentence, score = self.answer(article, question, remember=False)
            score += 0.3 * (article.words - 1) if sentence else 0
            if score > best[2]:
                best = (article, sentence, score)
        if best[0]:
            self.answer(best[0], question)               # mark the sentence as said
        return best

    # ---------- Reading the article ----------

    @staticmethod
    def who_did(article, verb):
        """A sentence that says WHO invented / wrote / founded... this, or None.
        It must name the thing (or start with "It"), and a person must be the one who did it:
        "... was discovered by Alexander Fleming" / "Alexander Graham Bell was the first to patent..."
        """
        did = DID_WORDS[verb.lower()]
        squash = lambda text: re.sub(r"[^a-z0-9]", "", text.lower())
        thing = squash(re.sub(r"\(.*\)|^(?:The|A|An) ", "", article.title))
        for sentence in article.sentences[:60]:
            if thing not in squash(sentence) and not re.match(r"It\b", sentence):
                continue
            by = re.search(rf"\b(?:{did})\b[^.;]{{0,60}}?\bby (?:(?:the )?(?:[a-z-]+|[A-Z][a-z]+(?:ish|an|ese|ch)) ){{0,4}}({A_NAME})", sentence)
            doer = re.match(rf"({A_NAME})(?:,[^,]{{0,60}},)?[^.;]{{0,60}}?\b(?:{did})\b(?! (?:by|in|on|at)\b)", sentence)
            if by and not NOT_A_NAME.match(by.group(1)) and squash(by.group(1)) != thing:
                return speakable(sentence)
            if doer and not NOT_A_NAME.match(doer.group(1)) and thing not in squash(doer.group(1)) \
                    and not re.search(rf"\b(?:was|were|is|are) (?:{did})\b", doer.group(0)):
                return speakable(sentence)
        return None

    def answer(self, article, question, remember=True):
        """The sentence that best answers the question, and its score (0 = nothing fits)."""
        asked = stems(content_words(question)) - stems(content_words(article.title))
        for word, forms in IRREGULAR.items():
            if word in content_words(question):
                asked |= stems(forms.split())
        clues = [want for kind, want in CLUES if kind.search(question)]
        measure = MEASURE.search(question)
        follow_up = REFERS_BACK.search(question)    # "where was HE born?": prefer sentences about him
        title_words = set(re.findall(r"\w+", re.sub(r"\(.*\)", "", article.title))) - {"The", "A", "An", "Of"}
        # "where was HE born?" shouldn't get "SHE was born in..." (his wife's sentence)
        asks = "he" if re.search(r"\b(?:he|his|him)\b", question, re.I) else \
            "she" if re.search(r"\b(?:she|her|hers)\b", question, re.I) else None
        other = {"he": r"^(?:She|Her)\b", "she": r"^(?:He|His)\b"}.get(asks)
        best, best_score = None, 0.0
        for index, sentence in enumerate(article.sentences[:120]):
            words = stems(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", sentence.lower()))
            plain = re.sub(r"\w+-(?=born|died)", "", sentence)        # "German-born" isn't a birth date
            hits = sum(bool(want.search(plain)) for want in clues)
            score = len(asked & words) + 0.8 * hits
            if ASKS_WHEN.search(question):
                if not HAS_DATE.search(plain):
                    continue
                if re.search(r"\bborn\b", question, re.I) and not re.search(r"\bborn\b", plain) \
                        and not (index < 2 and (LIVED.search(sentence) or re.search(r"\(born ", sentence))):
                    continue                        # any date isn't a birthday
            if measure:
                if re.search(r"\d", re.sub(YEAR, "", plain)):       # (a year isn't a size)
                    score += 0.4 if hits else 0     # a size is a number ("1,800 km/h" alone isn't)
                elif not re.search(r"\b(?:largest|biggest|smallest|tallest|oldest|fastest|longest)\b", plain, re.I):
                    score *= 0.5                    # "a very large cloud" doesn't say how big Saturn is
            if not score:
                continue
            score -= 0.005 * index                  # earlier = more important
            # (a sentence she already said may be repeated: it can be the right answer
            #  to "when was he born?" AND "where was he born?")
            if other and re.search(other, sentence):
                score -= 1.0
            if asks and name_first(sentence, article.title):
                score -= 1.0                        # "Hans Albert was born..." is about someone else
            if follow_up and (title_words & set(re.findall(r"\w+", sentence))
                              or re.match(r"(?:He|She|It|They|His|Her|Its)\b", sentence)):
                score += 0.3                        # the sentence is about the subject itself
            if score > best_score:
                best, best_score = index, score
        if best is None:
            return None, 0.0
        if remember:
            article.used.add(best)
        return speakable(article.sentences[best], keep_brackets=True), best_score

    @staticmethod
    def summary(article, count=None):
        """The next sentences of the article (the first ones the first time)."""
        count = count or config.ENCYCLOPEDIA_SENTENCES
        parts = []
        while article.told < len(article.sentences) and len(parts) < count:
            index = article.told
            article.told += 1
            if index in article.used:
                continue
            article.used.add(index)
            parts.append(shorter(speakable(article.sentences[index])))
            if sum(len(p) for p in parts) > 260:        # short enough to listen to
                break
        return " ".join(p for p in parts if p) or None

    @staticmethod
    def has_more(article):
        return any(i not in article.used for i in range(article.told, len(article.sentences)))

    def define(self, word):
        """WordNet meanings: [(kind, definition, example), ...], the most common first."""
        if not self.ready:
            return []
        word = word.lower().strip()
        rows = self._rows("SELECT kind, definition, example FROM words WHERE word=? ORDER BY rank", word)
        return rows or self._rows("SELECT kind, definition, example FROM words WHERE word=? ORDER BY rank",
                                  singular(word))


# Everyday words whose Wikipedia page has a different name ("planes" is also a
# genus of crabs; "aliens" is "Extraterrestrial life")
# (added to the list above: a second "ALIASES = {...}" here used to REPLACE it, so "ww2" was lost)
ALIASES.update({"plane": "airplane", "planes": "airplane", "aeroplane": "airplane", "aliens": "extraterrestrial life",
           "alien": "extraterrestrial life", "ufo": "unidentified flying object", "ufos": "unidentified flying object",
           "pyramids": "egyptian pyramids", "the pyramids": "egyptian pyramids", "the pyramid": "egyptian pyramids",
           "phones": "mobile phone", "phone": "mobile phone", "cell phone": "mobile phone", "wifi": "wi-fi",
           "the internet": "internet", "dinosaurs": "dinosaur", "volcanoes": "volcano", "earthquakes": "earthquake",
           "the moon": "moon", "the sun": "sun", "computers": "computer", "robots": "robot", "magnets": "magnet",
           # the everyday word for a subject ("what about math" found "New Math", a real chat)
           "math": "mathematics", "maths": "mathematics", "soccer": "association football",
           "football": "association football", "horses": "horse", "video games": "video game",
           "volcanoes": "volcano",
           # Iraqi cities, as Whisper sometimes writes them ("Kerbera", "Najif")
           "kerbera": "karbala", "kerbela": "karbala", "kerbala": "karbala", "karbalaa": "karbala", "najif": "najaf", "nadjaf": "najaf",
           "basrah": "basra", "mosel": "mosul", "arbil": "erbil", "hilla": "hillah"})


class Shelf:
    """Several encyclopedias, asked in order: Simple English Wikipedia first (easy
    English, good for speaking), then the full English Wikipedia (6 million
    articles) for subjects Simple Wikipedia doesn't have. Same methods as one."""

    def __init__(self, paths):
        self.books = [book for book in (Encyclopedia(p) for p in paths) if book.ready]
        self.ready = bool(self.books)

    def about(self, subject, hint=""):
        subject = ALIASES.get(subject.lower().strip(" ?!."), subject)
        choices = None
        for book in self.books:
            found = book.about(subject, hint)
            if isinstance(found, Article):
                return found
            choices = choices or found         # "Mercury: which one?" from the first that has it
        return choices

    def find_in_question(self, question, limit=4):
        for book in self.books:
            found = book.find_in_question(question, limit)
            if found:
                return found
        return []

    def best_answer(self, question):
        best = (None, None, 0.0)
        for book in self.books:
            found = book.best_answer(question)
            # the big Wikipedia must CLEARLY beat Simple Wikipedia's answer: "capital of australia"
            # got "Its capital city is Canberra" (0.99) from Simple, then the full one's
            # "Liberal Party of the Australian Capital Territory" won by a hair
            if found[2] > best[2] + (0.5 if best[0] else 0):
                best = found
            if best[2] >= config.ENCYCLOPEDIA_ANSWER_MIN:
                break                          # good enough: no need for the big one
        return best

    def same_article(self, article):
        """The articles with exactly this title in all the encyclopedias, this one first."""
        found = [article]
        for book in self.books:
            rows = book._rows("SELECT id FROM articles WHERE key=? AND disambiguation=0", article.title.lower())
            other = book._article(rows[0][0]) if rows else None
            if other and other.sentences[:1] != article.sentences[:1]:
                found.append(other)
        return found

    def answer(self, article, question, remember=True):
        """This article's answer. If it has none, the other encyclopedia's article with the same title."""
        sentence, score = self.books[0].answer(article, question, remember)
        if score < config.ENCYCLOPEDIA_ANSWER_MIN:
            for other in self.same_article(article)[1:]:
                found = self.books[0].answer(other, question, False)
                if found[1] >= config.ENCYCLOPEDIA_ANSWER_MIN:
                    return found
        return sentence, score

    def who_did(self, article, verb):
        return next((s for a in self.same_article(article) if (s := Encyclopedia.who_did(a, verb))), None)

    def define(self, word):
        for book in self.books:
            if book.has_words:
                return book.define(word)
        return []

    summary = staticmethod(Encyclopedia.summary)
    has_more = staticmethod(Encyclopedia.has_more)
