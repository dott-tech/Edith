"""
corrections.py - understanding when you CORRECT Eidith.

When she gets something wrong, people don't repeat themselves word for word.
They say "no, I meant...", "that's not what I asked", "I was joking", or
"you should've said...". A normal intent classifier sees "no, I meant the
planet" as just "no", so these are recognized here, by their shape, BEFORE
the classifier gets a say.

read(text) returns a Correction, or None if the message isn't one:

  kind        example                                   what she does (brain.py)
  ----------  ----------------------------------------  ---------------------------------------
  meant       "no, I meant the planet"                  answers "the planet" instead; if it's a
              "I was asking about outer space"          rewording of what you said before, she
                                                        learns what that meant
  instead     "no not that, tell me about tigers"       drops the last answer, does the new thing
  wrong       "that's not what I asked"                 says sorry and asks "what did you mean?";
              "you didn't understand me"                your answer teaches her
  was         "I was joking", "I was complimenting you" now she knows what your last message was
  should_say  "you should've said 'not much'"           saves that as her reply to your last message
  teach_reply "when I say hi, say 'yo!'"                saves a reply for that message
  name        "no, I'm Dott"                            she had your name wrong
  undo        "no, that's wrong" right after she        forgets what she just learned
              learned something
"""
import re
from dataclasses import dataclass

NO = r"(?:no+|nope|nah|wait|nuh uh)"


@dataclass
class Correction:
    kind: str
    rest: str = ""         # the new meaning / request / reply
    said: str = ""         # teach_reply: the message the reply is for
    label: str = ""        # was: what the last message was (an intent name)


# "when i say whats up, you say not much" / "if i say hi reply with yo"
TEACH_REPLY = re.compile(
    r"^(?:so\s+)?(?:when(?:ever)?|if)\s+(?:i|someone|somebody|anyone|people)\s+(?:say|says|tell you|ask|asks)\s+"
    r"[\"']?(.+?)[\"']?\s*,?\s+(?:then\s+)?(?:you\s+)?(?:should\s+|can\s+|have\s+to\s+)?"
    r"(?:say|answer|reply|respond)(?:\s+with)?\s*:?\s+[\"']?(.+?)[\"']?\s*$", re.IGNORECASE)

# "you should have said not much" / "you should say hi back" / "say 'cool' next time"
SHOULD_SAY = re.compile(
    rf"^(?:{NO}[\s,.!]+)?(?:you\s+|u\s+)?(?:should(?:'ve|\s+have|\s+of)?|shoulda|could(?:'ve|\s+have)|need\s+to|"
    r"are\s+supposed\s+to|were\s+supposed\s+to)\s+(?:said|say|answered|answer|replied|reply)"
    r"(?:\s+(?:something\s+like|like|with))?\s*:?\s+[\"']?(.+?)[\"']?\s*$"
    r"|^(?:next\s+time\s+)?(?:just\s+)?say\s+[\"']?(.+?)[\"']?\s+(?:instead|next\s+time)\s*[.!]*$"
    r"|^next\s+time,?\s+(?:you\s+)?(?:should\s+)?(?:just\s+)?(?:say|answer|reply)(?:\s+with)?\s*:?\s+[\"']?(.+?)[\"']?\s*$"
    r"|^(?:the\s+)?(?:right|correct|better|proper)\s+(?:answer|reply|response)\s+(?:is|was|would\s+be)\s*:?\s+[\"']?(.+?)[\"']?\s*$",
    re.IGNORECASE)

# "i was joking" / "no i'm just kidding lol" / "i was complimenting you"
WAS = re.compile(
    rf"^(?:{NO}[\s,.!]+)?(?:i\s+was|i'?m|im|i\s+am)\s+(?:just\s+|only\s+)?"
    r"(joking|kidding|teasing(?:\s+you)?|messing\s+with\s+you|playing(?:\s+with\s+you)?|trolling(?:\s+you)?|"
    r"complimenting\s+you|praising\s+you|being\s+nice|being\s+sarcastic|being\s+serious|serious|"
    r"thanking\s+you|saying\s+(?:hi|hello|thanks|thank\s+you|bye|goodbye)|greeting\s+you|"
    r"apologi[sz]ing|saying\s+sorry|insulting\s+you)"
    r"(?:\s+(?:lol|haha|lmao|bro|eidith))*\s*[.!]*$", re.IGNORECASE)
WAS_LABELS = {"joking": "joking", "kidding": "joking", "teasing": "joking", "messing": "joking", "playing": "joking",
              "trolling": "joking", "complimenting": "compliment", "praising": "compliment", "being nice": "compliment",
              "being sarcastic": "sarcastic", "being serious": "serious", "serious": "serious",
              "thanking": "thanks", "saying thanks": "thanks", "saying thank": "thanks", "saying hi": "greeting",
              "saying hello": "greeting", "greeting": "greeting", "saying bye": "goodbye", "saying goodbye": "goodbye",
              "apologi": "sorry", "saying sorry": "sorry", "insulting": "insult"}

# "no i meant the planet" / "i was asking about outer space" / "what i meant is..."
MEANT = re.compile(
    rf"^(?:{NO}[\s,.!]+)?(?:i\s+(?:just\s+)?meant|i\s+mean|what\s+i\s+mean[t]?\s+(?:is|was)|"
    r"i'?m\s+saying|im\s+saying|i\s+was\s+saying|i\s+said|"
    r"i'?m\s+(?:talking|asking)\s+about|im\s+(?:talking|asking)\s+about|i\s+was\s+(?:talking|asking)\s+about|"
    r"i\s+asked\s+(?:about|for)|i\s+wanted(?:\s+to\s+know\s+about)?|i\s+want(?:ed)?\s+to\s+know\s+about)"
    r"[\s,:]+(?:like\s+|that\s+)?(.+?)\s*$", re.IGNORECASE)

# "no not that, tell me about tigers": a "no" followed by a clear new request
# ("wait" counts only with "not that": "wait what are you running on?" is just a new question)
INSTEAD = re.compile(
    r"^(?:no+|nope|nah|nuh uh|wait(?=[\s,.!]+not\b))[\s,.!]+(?:not\s+(?:that|this|those|it|the\s+\w+)(?:\s+one)?[\s,.!]+)?(?:i\s+want\s+|give\s+me\s+)?"
    r"((?:tell\s+me|what|who|whats|what's|where|when|how|why|give\s+me|show\s+me|can\s+you|could\s+you|"
    r"let'?s|lets|play|explain|define|teach\s+me|quiz\s+me|do\s+you\s+know)\b.+)$", re.IGNORECASE)

# "that's not what i asked" / "you didn't understand me" / "wrong"
WRONG = re.compile(
    rf"^(?:{NO}[\s,.!]+)?(?:"
    r"(?:that'?s|thats|that\s+is|this\s+is|you'?re|youre|ur|you\s+are)\s+(?:not\s+(?:what\s+i\s+(?:asked|meant|said|wanted|mean)|"
    r"it|right|correct|the\s+answer|the\s+point|related|what\s+i'?m\s+(?:asking|saying))|wrong|off|way\s+off|incorrect)"
    r"|(?:you|u)\s+(?:didn'?t|did\s+not|don'?t|do\s+not|dont|didnt)\s+(?:understand|get|hear)\s*(?:me|it|that|what\s+i\s+(?:meant|said|asked))?"
    r"|(?:you\s+)?(?:misunderstood|misheard|got\s+(?:it|that|me)\s+wrong)(?:\s+me)?"
    r"|not\s+what\s+i\s+(?:meant|asked|said|wanted)|wrong(?:\s+answer)?|that\s+makes\s+no\s+sense"
    r"|that\s+doesn'?t\s+make\s+(?:any\s+)?sense|what\s+are\s+you\s+(?:talking\s+about|saying)|"
    r"that\s+wasn'?t\s+(?:my\s+question|what\s+i\s+(?:asked|meant))"
    r")(?:[\s,.!?]+(?:lol|bro|eidith|dude))*\s*[.!?]*", re.IGNORECASE)

# "no im dott" / "no, my name is dott" / "its me, dott"
NAME = re.compile(rf"^(?:{NO}[\s,.!]+)(?:i'?m|im|i\s+am|it'?s|its|this\s+is|my\s+name\s+is|my\s+name'?s|call\s+me)"
                  r"\s+([a-z][a-z'-]+)\s*[.!]*$", re.IGNORECASE)

# "say 'not much'" / "you should say not much" -> "not much"
SAY_PREFIX = re.compile(r"^(?:you\s+)?(?:should\s+)?(?:just\s+)?(?:say|answer|reply)(?:\s+with)?\s*:?\s+", re.IGNORECASE)

UNDO = re.compile(r"^(?:no|nope|nah|wrong|wait)\b|\bnot\s+(?:talking\s+about|what\s+i\s+(?:meant|said)|the\s+answer|right)\b"
                  r"|^that'?s\s+(?:wrong|not)\b|^(?:don'?t|do\s+not)\s+(?:learn|remember|save)\s+that\b|^forget\s+(?:it|that)\b",
                  re.IGNORECASE)


def read(text):
    """What kind of correction is this message? None if it isn't one."""
    text = text.strip()
    match = TEACH_REPLY.match(text)
    if match:
        return Correction("teach_reply", rest=match.group(2), said=match.group(1))
    match = SHOULD_SAY.match(text)
    if match:
        return Correction("should_say", rest=next(g for g in match.groups() if g))
    match = WAS.match(text)
    if match:
        what = match.group(1).lower()
        label = next((v for k, v in WAS_LABELS.items() if what.startswith(k)), "joking")
        return Correction("was", label=label)
    match = NAME.match(text)
    if match:
        return Correction("name", rest=match.group(1))
    match = INSTEAD.match(text)
    if match:
        return Correction("instead", rest=match.group(1))
    # "that's not what i asked, i meant X": the X counts
    wrong = WRONG.match(text)
    after = text[wrong.end():].strip(" ,.!") if wrong else text
    match = MEANT.match(after)
    if match and len(match.group(1).strip(" .!?")) > 1:
        return Correction("meant", rest=match.group(1).strip(" .!"))
    if wrong and not after:
        return Correction("wrong")
    return None


def what_was_meant(text):
    """The answer to "what did you mean?": "i meant a fun fact" -> "a fun fact"."""
    match = MEANT.match(text.strip())
    return match.group(1).strip(" .!") if match else text.strip()
