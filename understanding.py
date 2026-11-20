"""
understanding.py - reading a message the way a person would, beyond its topic.

The classifier answers ONE question: "which topic is this?" But "i had an exam",
"i have an exam" and "my exam didn't go well" are all the same topic, and need
three different replies. This file reads the other things people hear:

- tense:        did it already happen, or is it coming?       ("had" / "will have")
- outcome:      did it go well or badly?                      ("didn't go well", "i aced it")
- frustration:  are you annoyed with HER?                     ("i just told you", "you're not listening")
- grief:        did someone die?                              ("my grandpa passed away")
- talk about:   "let's talk about geometry"                   -> "geometry"
- no, but:      "no, tell me about the moon instead"          -> "tell me about the moon instead"
- echo:         "my exam didn't go well" -> "your exam didn't go well" (to say it back)

Everything is plain rules (regular expressions), so every decision can be explained.
"""
import re

# ---------- Tense ----------
PAST = re.compile(r"\b(?:had|was|were|went|did|got|took|passed|failed|finished|yesterday|last (?:night|week|month|year)|"
                  r"earlier today|this morning|already|just (?:had|finished|got|did))\b", re.IGNORECASE)
FUTURE = re.compile(r"\b(?:will|won'?t|gonna|going to|tomorrow|next (?:week|month|year|monday|tuesday|wednesday|thursday|"
                    r"friday|saturday|sunday)|tonight|soon|in (?:a|an|\d+|two|three|a few) (?:days?|weeks?|hours?)|"
                    r"have an?|have my|i'?ve got an?|coming up|upcoming)\b", re.IGNORECASE)


def tense(text):
    """'past', 'future' or None. Past wins ("i had my exam tomorrow" is rare)."""
    if PAST.search(text):
        return "past"
    if FUTURE.search(text):
        return "future"
    return None


# ---------- Outcome: how did it go? ----------
BAD_OUTCOME = re.compile(
    r"\b(?:didn'?t|did not|wasn'?t|was not|not)\s+(?:go\s+)?(?:well|good|great|fine|okay|ok|so well|that well|so good|that good)\b|"
    r"\bdidn'?t (?:go|turn out) (?:as planned|the way i wanted)\b|\bwent (?:badly|bad|terrible|terribly|horrible|horribly|awful|wrong|"
    r"not so well|poorly)\b|\b(?:bombed|flunked|failed|messed (?:it )?up|screwed (?:it )?up|blew it|choked)\b|"
    r"\bdidn'?t (?:pass|win|get (?:in|it|the job|accepted))\b|\b(?:bad|low|terrible) (?:grade|mark|score|result)s?\b|"
    r"\b(?:it|that|the \w+) (?:was|went) (?:so |really |very )?(?:bad|terrible|awful|horrible|hard|a disaster|rough|the worst)\b|"
    r"\b(?:it|that) sucked\b|\bwe lost\b|\bi lost the\b|\bgot rejected\b|\bwas cancell?ed\b", re.IGNORECASE)
GOOD_OUTCOME = re.compile(
    r"\bwent (?:well|great|good|fine|okay|ok|amazing|perfect|perfectly|better than)\b|\b(?:passed(?! away)|aced|nailed it|crushed it|killed it)\b|"
    r"\bgot (?:an? a\b|full marks|a good grade|a high score|the job|accepted|in)\b|\b(?:it|that) was (?:so |really |very )?(?:easy|good|great|"
    r"fine|amazing|awesome|fun|perfect)\b|\bwe won\b|\bi won\b|\bdid (?:great|well|good|amazing)\b", re.IGNORECASE)


def outcome(text):
    """'good', 'bad' or None. Bad is checked first: "it didn't go well" has "well" in it."""
    if BAD_OUTCOME.search(text):
        return "bad"
    if GOOD_OUTCOME.search(text):
        return "good"
    return None


# ---------- She misunderstood, and you're annoyed ----------
FRUSTRATED = re.compile(
    r"\b(?:i (?:just|already) (?:told|said)(?: you)?(?: that)?|i said that already|you'?re not (?:even )?listening|"
    r"are you (?:even )?listening|you (?:don'?t|do not|never) (?:understand|get) me|you'?re not getting (?:it|me)|"
    r"(?:that'?s|that is) not what i said|you'?re not making sense|you(?:'re| are) confusing me|i'?m (?:so )?lost|"
    r"pay attention|read what i (?:said|wrote)|did you even read|you forgot what i said|you already asked (?:me )?that|"
    r"why are you asking (?:me )?(?:that|again)|i literally just said|ugh,? you|what are you even saying)\b",
    re.IGNORECASE)


def frustrated(text):
    return bool(FRUSTRATED.search(text))


# ---------- Someone died ----------
GRIEF = re.compile(
    r"\b(?:passed away|died|has died|is dead|was killed|funeral|lost my (?:mom|mother|dad|father|grand\w*|brother|sister|"
    r"uncle|aunt|cousin|friend|best friend|son|daughter|wife|husband|baby|dog|cat|pet))\b", re.IGNORECASE)


def grief(text):
    return bool(GRIEF.search(text))


# ---------- "let's talk about geometry" ----------
TALK_ABOUT = re.compile(
    r"^(?:no,?\s+|ok(?:ay)?,?\s+|so,?\s+|well,?\s+|actually,?\s+)*(?:i\s+(?:want(?:ed)?|wanna|would like|'?d like)\s+to\s+talk|"
    r"i\s+wanna\s+talk|let'?s\s+(?:talk|chat)|can\s+we\s+(?:talk|chat)|could\s+we\s+(?:talk|chat)|talk\s+to\s+me)\s+"
    r"(?:about|on)\s+(.+?)\s*[.!?]*$", re.IGNORECASE)


def talk_about(text):
    """'no i wanna talk about geometry' -> 'geometry' (or None)."""
    match = TALK_ABOUT.match(text.strip())
    if not match:
        return None
    subject = re.sub(r"^(?:the|a|an|some)\s+", "", match.group(1).strip(), flags=re.IGNORECASE)
    if VAGUE.match(subject):
        return None            # "let's talk about something else" = change the topic, not an album called that
    return subject if subject and len(subject.split()) <= 6 else None


VAGUE = re.compile(r"^(?:something(?: else)?|anything(?: else)?|whatever|stuff|other (?:stuff|things)|"
                   r"a different (?:topic|thing)|another (?:topic|thing)|it|that|this)\W*$", re.IGNORECASE)


# ---------- "no, but X" ----------
NO_BUT = re.compile(r"^(?:no|nah|nope|not really|no thanks|no thank you)\b[,.!]?\s+(?:thanks,?\s+|thank you,?\s+)?"
                    r"(?:but\s+|instead\s+|actually\s+|rather\s+)?(.+)$", re.IGNORECASE)
JUST_NO = re.compile(r"^(?:i'?m good|i'?m fine|it'?s (?:fine|okay|ok)|maybe later|not now|i don'?t want (?:to|it)|thanks?|"
                     r"that'?s okay|i'?m okay|no|nope|nah)\W*$", re.IGNORECASE)


def no_but(text):
    """'no, tell me about the moon instead' -> 'tell me about the moon instead'. None for a plain no."""
    match = NO_BUT.match(text.strip())
    if not match:
        return None
    rest = match.group(1).strip()
    if JUST_NO.match(rest) or len(rest.split()) < 2:
        return None
    return rest


# ---------- Saying it back: "my exam" -> "your exam" ----------
SWAP = {"i": "you", "i'm": "you're", "im": "you're", "i've": "you've", "ive": "you've", "i'll": "you'll", "i'd": "you'd",
        "me": "you", "my": "your", "mine": "yours", "myself": "yourself", "we": "you",
        "our": "your", "us": "you", "we're": "you're", "you": "I", "your": "my", "yours": "mine", "yourself": "myself",
        "you're": "I'm", "youre": "I'm"}
ABOUT_YOU = {"i", "i'm", "im", "i've", "ive", "i'll", "i'd", "my", "we", "we're", "our", "me", "it", "it's",
             "the", "this", "that", "today", "yesterday", "he", "she", "they", "he's", "she's", "his", "her", "their"}
FILLER_START = re.compile(r"^(?:(?:actually|well|so|ok|okay|yeah|yes|no|nah|um+|uh+|like|honestly|anyway|lol|haha|bro|dude|man|"
                          r"idk|i don'?t know|i guess|i mean|tbh|hmm+)\b[,.!]?\s*)+", re.IGNORECASE)


# Messages that hand the turn back to her: saying them back makes no sense
NOT_NEWS = re.compile(r"\b(?:you tell me|you pick|you choose|you decide|up to you|i don'?t know|idk|no idea|"
                      r"what do you mean|wdym)\b", re.IGNORECASE)


def echo(text, max_words=9):
    """The message said back from the other side: 'my exam didn't go well' -> 'your exam didn't go well'.
    Only the first clause, and only if it's short enough to repeat naturally. None if not."""
    clause = re.split(r"[.!?;]|,\s*(?:but|and|so|because)\b|\s+(?:but|because)\s+", text.strip())[0]
    clause = FILLER_START.sub("", clause).strip(" ,")
    if NOT_NEWS.search(clause):
        return None                                    # "idk you tell me" -> never "You don't know I tell you?"
    words = clause.split()
    if not 2 <= len(words) <= max_words or "?" in text[:len(clause) + 1]:
        return None
    if words[0].lower() not in ABOUT_YOU:
        return None                                    # "tell me about the moon" is a request, not news
    swapped = []
    for i, word in enumerate(words):
        lower = word.lower()
        if lower == "you" and i > 0 and (words[i - 1].lower() in ("to", "with", "for", "at", "about", "like", "tell", "told")
                                         or i == len(words) - 1
                                         or (i + 1 < len(words) and words[i + 1].lower() == "to")):
            swapped.append("me")    # "i told you" -> "you told me"; "i want you to ease up" -> "you want me to ease up"
        elif lower in ("am", "was") and i > 0 and words[i - 1].lower() == "i":
            swapped.append("are" if lower == "am" else "were")     # "i was" -> "you were" (but "it was" stays)
        else:
            swapped.append(SWAP.get(lower, word))
    said = " ".join(swapped)
    return said[0].upper() + said[1:]
