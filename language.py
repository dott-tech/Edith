"""
language.py - reading a message the way a person would, before the brain sees it.

1. normalize(): texting -> plain English
   - slang from data/slang.json ("wyd" -> "what are you doing", "ily" -> "i love you")
   - stretched words ("sooo" -> "so", "hiii" -> "hi"): letters repeated 3+ times
     are shortened until the word is one she knows
2. negated_feeling(): "i'm NOT sad", "i'm not tired at all" -> the feeling that is
   denied ("sad"), so she doesn't send sympathy for a feeling you don't have
3. correct_spelling(): "what is machiene learning" -> "what is machine learning".
   Only used to LOOK THINGS UP (trivia, encyclopedia) when the first try found
   nothing, never on the whole message: "my name is Alawy" must stay Alawy.
4. split_compound(): a sentence made of two clauses, and which one is the POINT
   - "X but Y", "X, however Y"        -> Y is the point (contrast)
   - "even though X, Y", "although X Y" -> Y is the point (contrast)
   - "X because Y", "X since Y"         -> X is the point (Y is the reason)
   - "X so I Y"                         -> both matter (cause -> result)
"""
import difflib
import json
import re
from functools import lru_cache

import config

SLANG_FILE = config.DATA_DIR / "slang.json"
_slang = {k.lower(): v for k, v in json.loads(SLANG_FILE.read_text(encoding="utf-8")).items()
          if not k.startswith("_")} if SLANG_FILE.exists() else {}


def _known_words():
    """Every word in her training sentences and replies: used to fix stretched words."""
    data = json.loads(config.INTENTS_FILE.read_text(encoding="utf-8"))
    words = set()
    for intent in data["intents"]:
        for text in intent["patterns"] + intent.get("replies", []):
            words.update(re.findall(r"[a-z']+", text.lower()))
    return words


KNOWN = _known_words()
STRETCHED = re.compile(r"([a-z])\1{2,}")


def _unstretch(word):
    """'sooo' -> 'so', 'goood' -> 'good', 'hiii' -> 'hi', 'lmaooo' -> 'lmao'."""
    if not STRETCHED.search(word):
        return word
    two = STRETCHED.sub(r"\1\1", word)
    one = STRETCHED.sub(r"\1", word)
    if two in KNOWN:
        return two
    return one if one in KNOWN or two not in KNOWN else two


def normalize(text):
    """Texting -> plain words. Keeps the person's punctuation and capitals elsewhere."""
    def fix(match):
        word = match.group(0)
        lower = _unstretch(word.lower())
        if lower in _slang:
            return _slang[lower]
        return lower if lower != word.lower() else word
    return re.sub(r"[A-Za-z0-9/']+", fix, text).strip()


# ---------- Spelling ----------

def _vocabulary():
    """Words she knows, most common first: her word vectors' vocabulary (from 30 million
    words of text) + every word of her own training sentences."""
    path = config.WORD_VECTORS_DIR / "vocab.json"
    words = json.loads(path.read_text(encoding="utf-8"))[:60000] if path.exists() else []
    return set(words) | KNOWN, words


VOCAB, _BY_FREQUENCY = _vocabulary()
_BUCKETS = {}
for _word in _BY_FREQUENCY:
    if len(_word) >= 3:
        _BUCKETS.setdefault(_word[0], []).append(_word)


@lru_cache(maxsize=5000)
def _closest(word):
    if len(word) < 4 or word in VOCAB or not word.isalpha():
        return word
    # same first letter, about the same length: fast, and typos rarely change the first letter
    candidates = [w for w in _BUCKETS.get(word[0], []) if abs(len(w) - len(word)) <= 2]
    match = difflib.get_close_matches(word, candidates, n=1, cutoff=0.8)
    return match[0] if match else word


def correct_spelling(text):
    """'machiene lerning' -> 'machine learning'. Words she knows are never changed."""
    return re.sub(r"[A-Za-z]+", lambda m: _closest(m.group(0).lower()) if m.group(0).lower() not in VOCAB
                  else m.group(0), text)


# ---------- Negation ----------

# Feelings that are BAD to have: "i'm not sad" means you're okay
BAD_FEELINGS = {"sad", "tired", "bored", "upset", "angry", "mad", "sick", "lonely", "stressed", "worried",
                "scared", "nervous", "depressed", "down", "anxious", "exhausted", "sleepy", "annoyed", "hungry",
                "afraid", "frustrated", "unhappy", "miserable", "hurt", "busy", "confused", "lost"}
NEGATED = re.compile(
    r"^(?:(?:well|honestly|actually|no|nah|nope),?\s+)*"
    r"(?:i'?m|im|i am|i feel|i'?m feeling|i am feeling|feeling)\s+(?:not|never|no longer)\s+"
    r"(?:so |really |very |that |too |even |feeling |a bit |at all )?([a-z]+)(?:\s+(?:at all|anymore|any more|now|today))?"
    r"[\s!.]*$"
    r"|^i (?:don'?t|do not) feel\s+(?:so |really |very |that |too )?([a-z]+)(?:\s+(?:at all|anymore|any more))?[\s!.]*$",
    re.IGNORECASE)


def negated_feeling(text):
    """'i'm not tired at all' -> 'tired'; 'i'm not happy' -> None (that one IS bad news)."""
    match = NEGATED.match(text.strip())
    if not match:
        return None
    word = (match.group(1) or match.group(2)).lower()
    return word if word in BAD_FEELINGS else None


# ---------- Compound sentences ----------

PRONOUN = r"(?:i|i'm|im|i'll|i've|i'd|my|we|we're|it|it's|that|this|you|he|she|they|there|today)\b"
COMPOUND = [
    # "even though i failed, i'm okay" -> the point is "i'm okay"
    ("contrast", re.compile(rf"^(?:even though|although|though|even if)\s+(?P<other>.+?)(?:,\s*|\s+)(?P<main>{PRONOUN}.+)$",
                            re.IGNORECASE)),
    # "i love football but my team lost today" -> the point is "my team lost today"
    ("contrast", re.compile(r"^(?P<other>.+?),?\s+(?:but|however|though|yet)\s+(?P<main>.+)$", re.IGNORECASE)),
    # "i'm happy because it's friday" -> the point is "i'm happy"
    ("reason", re.compile(r"^(?P<main>.+?),?\s+(?:because|since)\s+(?P<other>.+)$", re.IGNORECASE)),
    # "i was bored so i came to talk to you" -> cause and result: both
    ("result", re.compile(rf"^(?P<other>.+?),?\s+(?:so|so that|and so)\s+(?P<main>{PRONOUN}.+)$", re.IGNORECASE)),
]


def split_compound(text):
    """-> (kind, main clause, other clause), or None if it isn't a two-clause sentence.
    Both clauses need at least 2 words ("not bad but okay" isn't worth splitting)."""
    sentence = text.strip().rstrip(".!")
    for kind, pattern in COMPOUND:
        match = pattern.match(sentence)
        if match:
            main, other = match.group("main").strip(" ,"), match.group("other").strip(" ,")
            if len(main.split()) >= 2 and len(other.split()) >= 2:
                return kind, main, other
    return None
