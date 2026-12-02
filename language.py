"""
language.py - reading a message the way a person would, before the brain sees it.

1. normalize(): texting -> plain English
   - slang from data/slang.json ("wyd" -> "what are you doing", "ily" -> "i love you")
   - stretched words ("sooo" -> "so", "hiii" -> "hi"): letters repeated 3+ times
     are shortened until the word is one she knows
2. negated_feeling(): "i'm NOT sad", "i'm not tired at all" -> the feeling that is
   denied ("sad"), so she doesn't send sympathy for a feeling you don't have
3. correct_spelling(): "what is machiene learning" -> "what is machine learning".
   The brain reads BOTH versions of a message and keeps the corrected one only if
   it understands it better (brain.py), so "my name is Alawy" stays Alawy.
   Tech words people really type ("backend", "config") are never "fixed".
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

# Her training sentences spell her name "eidith", but people write "Edith". The brain reads
# the training spelling. Other people ("Edith Piaf", "my friend Edith") stay as typed.
TRAINED_NAME = "eidith"
OTHER_EDITH = re.compile(
    r"\b(?:sister|brother|friend|mom|mother|aunt|cousin|grandma|grandmother|daughter|wife|girlfriend|classmate|"
    r"roommate|teacher|professor|doctor|boss|cat|dog)(?:'?s)?(?:\s+name)?(?:'s|\s+is|\s+was)?(?:\s+(?:named|called))?\s+$",
    re.IGNORECASE)


def to_trained_name(text):
    """'bye Edith' -> 'bye eidith', but 'who was Edith Piaf' stays the same."""
    def fix(match):
        before, after = text[:match.start()], text[match.end():]
        following = re.match(r"\s+([A-Za-z]+)", after)
        surname = following and (following.group(1).lower() not in KNOWN or (
            following.group(1)[0].isupper() and re.search(r"\b(?:who|about|by|was|is|did)\s+$", before, re.IGNORECASE)))
        return match.group(0) if surname or OTHER_EDITH.search(before) else TRAINED_NAME
    return re.sub(r"\bedith\b", fix, text, flags=re.IGNORECASE)


def to_shown_name(text):
    """Her replies always show her real name, even when they repeat your words."""
    return re.sub(rf"\b{TRAINED_NAME}\b", config.ROBOT_NAME, text, flags=re.IGNORECASE)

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


# How visitors really typed at the event test (December 2): English as a second language and quick
# typing. Only these exact phrases are changed, so a real word ("jock", "dam") elsewhere stays as it is.
ESL_PHRASES = [
    (r"\biam\b", "i am"),
    # "not edith iam sara": telling her their name
    # (only "not edith" / "not dott": "not bad im good" and "not today i am busy" are NOT names)
    (r"^\W*(?:no,?\s+)?(?:not|i'?m not|im not|i am not)\s+(?:edith|eidith|dott),?\s+(?:i am|i'm|im|it'?s|its|my name is)\s+(?!(?:happy|sad|good|fine|ok|okay|tired|bored|busy|here|back|sure|ready|human|real|right|sorry|lost|confused|angry|mad|serious|joking|kidding|done|new|not|a|an|the)\b)([a-z]+)\W*$", r"my name is \1"),
    (r"^\W*(?:any ?think|anything)?\s*(?:what\s+)?(?:do\s+|would\s+|can\s+)?(?:you|u)\s+(?:suggest|recommend)\W*$", "what should we talk about"),
    (r"^\W*what\s+(?:do|would|can)\s+(?:you|u)\s+(?:suggest|recommend)\W*$", "what should we talk about"),
    (r"^\W*(?:what|wat|wut)\s+up\s+with\s+(?:you|u)\W*$", "how are you"),
    (r"^\W*(?:what|wat|wut)\s+up\W*$", "what's up"),
    (r"^\W*(?:what|wat)\s+(?:going|goin)\s+on\W*$", "what's going on"),
    (r"\btell me (?:a |one )?(?:jock|jok|joek|jocke|joks|jocks|jokee)\b", "tell me a joke"),
    (r"\b(are|r) (you|u) (?:so |very )?(?:stupet|stuped|stupit|stuipd|stupd|stubid|stoopid)\b", r"\1 \2 stupid"),
    (r"\b(are|r) (you|u) (?:so |very )?(?:dam|dum|dumm)\b", r"\1 \2 dumb"),
    (r"^\W*what (?:are|r) (?:you|u) know\W*$", "what do you know"),
    (r"\bany ?think\b", "anything"),
    (r"\b(?:segastion|sugestion|sugesstion|suggesion|segestion|sagestion)s?\b", "suggest"),
    (r"\b(?:segast|sugest|sagest|segest)\b", "suggest"),
]


def normalize(text):
    """Texting -> plain words. Keeps the person's punctuation and capitals elsewhere."""
    for _ in range(2):          # twice: "any think ... segastion" first becomes "anything ... suggest"
        for pattern, fixed in ESL_PHRASES:
            text = re.sub(pattern, fixed, text, flags=re.IGNORECASE)

    def fix(match):
        word = match.group(0)
        lower = _unstretch(word.lower())
        if lower in _slang:
            return _slang[lower]
        return lower if lower != word.lower() else word
    text = re.sub(r"(?<=[a-z])=(?=[a-z])", "", text)      # a slipped finger: "ni=ew"
    return re.sub(r"[A-Za-z0-9/']+", fix, text).strip()


# ---------- Spelling ----------

def _vocabulary():
    """Words she knows, most common first: her word vectors' vocabulary (from 30 million
    words of text) + every word of her own training sentences."""
    path = config.WORD_VECTORS_DIR / "vocab.json"
    words = json.loads(path.read_text(encoding="utf-8"))[:60000] if path.exists() else []
    # + every word of her knowledge base: "overfitting" must never become "overfishing"
    facts = json.loads(config.KNOWLEDGE_FILE.read_text(encoding="utf-8")) if config.KNOWLEDGE_FILE.exists() else []
    known_facts = {w for f in facts for text in f["questions"] + [f["answer"]] for w in re.findall(r"[a-z']+", text.lower())}
    return set(words) | KNOWN | known_facts, words


VOCAB, _BY_FREQUENCY = _vocabulary()
_BUCKETS = {}
for _word in _BY_FREQUENCY:
    if len(_word) >= 3:
        _BUCKETS.setdefault(_word[0], []).append(_word)


# Real words people type that her vocabulary may not have: never "fix" these
# (measured on real chats: "backend" -> "backed", "config" -> "cong", "retrain" -> "restrain")
KEEP_WORDS = set("""github gitignore gpu cpu rtx gtx backend frontend config auth api apis npm python javascript
typescript html css sql postgres json repo repos deploy deploys deployed navbar popup retrain retrained retry fallback
fallbacks dataset datasets chatbot chatbots ai ml llm llms gpt tensorflow pytorch numpy pandas linux ubuntu wifi app apps
laptop smartphone youtube tiktok instagram discord minecraft fortnite roblox eidith edith kufa najaf whisper piper
hono netlify vercel cloudflare mockup mockups ui uis ux login signup chatgpt gemini
shitty shittier bullshit dumbass pissed fucking fuckin fucked asshole sucky lowkey highkey""".split())   # how people talk
_RANK = {w: i for i, w in enumerate(_BY_FREQUENCY)}


def _edits(a, b):
    """How many single-letter edits turn a into b (insert, delete, change, or swap two
    neighbours): 'trainning' -> 'training' is 1, 'teh' -> 'the' is 1."""
    previous2, previous = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], previous2[j - 2] + 1)
        previous2, previous = previous, row
    return previous[-1]


@lru_cache(maxsize=5000)
def _closest(word):
    """The word she knows that this typo most likely meant. Fewest edits wins
    (1 for short words, 2 for longer ones, 3 for very long ones), then the more common word.
    Unsure (two rare guesses, or nothing close): the word stays as typed."""
    if len(word) < 4 or word in VOCAB or word in KEEP_WORDS or not word.isalpha():
        return word
    # same first letter, about the same length: fast, and typos rarely change the first letter
    candidates = [w for w in _BUCKETS.get(word[0], []) if abs(len(w) - len(word)) <= 2]
    close = difflib.get_close_matches(word, candidates, n=8, cutoff=0.75)
    allowed = 1 if len(word) <= 5 else 2 if len(word) <= 9 else 3     # "intelegince" is 3 edits away
    scored = sorted((_edits(word, w), _RANK.get(w, 10 ** 6), w) for w in close)
    scored = [s for s in scored if s[0] <= allowed]
    return scored[0][2] if scored else word


# Two-word typos that each look like real words ("kind off" = "kind of")
TYPO_PHRASES = {r"\bkind off\b": "kind of", r"\bsort off\b": "sort of", r"\bfor ever\b": "forever",
                r"\bsuper intelligence\b": "superintelligence", r"\bwhats is\b": "what is",
                r"\bwhat's is\b": "what is", r"\bthank u\b": "thank you"}


def correct_spelling(text, keep=()):
    """'machiene lerning' -> 'machine learning'. Words she knows are never changed,
    and neither are the words in `keep` (the person's name)."""
    for pattern, fixed in TYPO_PHRASES.items():
        text = re.sub(pattern, fixed, text, flags=re.IGNORECASE)
    keep = {k.lower() for k in keep}
    return re.sub(r"[A-Za-z]+", lambda m: _closest(m.group(0).lower())
                  if m.group(0).lower() not in VOCAB and m.group(0).lower() not in keep else m.group(0), text)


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
