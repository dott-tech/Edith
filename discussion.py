"""
discussion.py - real back-and-forth discussions ("what do you think about AI?").

Her opinions live in data/opinions.json: for each topic, her position, reasons
(given one at a time), answers to common arguments, and what to say when you
agree or disagree. A discussion is a small state machine:

    you ask her opinion         -> her position + her first reason + a question
    "why?"                      -> her next reason
    an argument ("but AI takes jobs")  -> the answer to THAT argument (by its words)
    your own opinion ("i think it's mostly good") -> she relates it to her reasons
    "i agree" / "true"          -> glad + one more reason
    "i disagree" / "still disagree"   -> a fair, respectful reply
    "what about you?"           -> her position again

It stays open for a few messages (DISCUSSION_TURNS). She tracks which reasons and
answers she already used, so she never repeats herself. Plain rules again:
explainable, and she can't say something that isn't written in opinions.json.
"""
import json
import random
import re

import config

ASKS_OPINION = re.compile(
    r"\b(?:what do you think|what'?s your (?:opinion|view|take|thoughts?)|your (?:opinion|thoughts?)|how do you feel about|"
    r"do you think|are you for|are you against|good or bad|bad or good|better or worse|pros and cons|is it good|is it bad|"
    r"should (?:we|people|kids|students)|which is better|do you prefer|or\b.*\?)|"
    r"^\W*(?:is|are|should|can|will|does|do|isn'?t|aren'?t)\b.*\b(?:good|bad|better|worse|harmful|dangerous|helpful|useful|"
    r"worth it|okay|ok|healthy|addictive|important|the future|necessary|overrated|evil|safe|take over|replace|useless|"
    r"pointless|a waste|fair|too much)\b", re.IGNORECASE)
GIVES_OPINION = re.compile(
    r"\b(?:i (?:think|believe|feel|guess)|in my opinion|honestly|personally)\b|"
    r"\b(?:is|are) (?:so |really |very |kind of |mostly |actually )?(?:good|bad|great|terrible|useless|dangerous|overrated|"
    r"underrated|evil|amazing|helpful|harmful|pointless|important|the best|the worst|a waste)\b", re.IGNORECASE)
WHY = re.compile(r"^\W*(?:but\s+)?(?:why|how so|how come|like what|for example|explain|what do you mean|give me (?:a reason|an example))\b",
                 re.IGNORECASE)
AGREE = re.compile(r"^\W*(?:i agree|agreed|true|exactly|same|you'?re right|that'?s (?:true|right|fair)|yes|yeah|yep|right|"
                   r"good point|makes sense|fair enough|totally|definitely)\b", re.IGNORECASE)
DISAGREE = re.compile(r"\b(?:disagree|don'?t agree|not convinced|you'?re wrong|that'?s wrong|no way|i doubt it|nope|not really|"
                      r"agree to disagree|not true)\b", re.IGNORECASE)
YOUR_VIEW = re.compile(r"\b(?:what about you|and you|your opinion|what do you think|what'?s your (?:take|view|opinion))\b",
                       re.IGNORECASE)
CON = re.compile(r"^(?:but|and it|and they|and people)\b")      # reasons that are about the bad side
POSITIVE = re.compile(r"\b(?:good|great|helpful|useful|amazing|better|positive|fun|important|love|like|best|smart)\b", re.IGNORECASE)
NEGATIVE = re.compile(r"\b(?:bad|terrible|harmful|dangerous|useless|worse|negative|waste|evil|hate|addict\w*|worst|pointless|"
                      r"stupid|scary|boring)\b", re.IGNORECASE)


class Discussions:
    def __init__(self, path=None):
        data = json.load(open(path or config.DATA_DIR / "opinions.json", encoding="utf-8"))
        self.topics = data["topics"]
        self.lines = data["lines"]
        for topic in self.topics:
            topic["pattern"] = re.compile(r"\b(?:" + "|".join(topic["keywords"]) + r")\b", re.IGNORECASE)
        self.state = None          # {"topic", "reasons_used", "counters_used", "turn", "disagreed"}

    def reset(self):
        self.state = None

    def find_topic(self, text):
        """The topic this message is about (the one with the longest keyword match)."""
        best, length = None, 0
        for topic in self.topics:
            match = topic["pattern"].search(text)
            if match and len(match.group(0)) > length:
                best, length = topic, len(match.group(0))
        return best

    def reply(self, text, turn):
        """Her next move in a discussion, or None if this message isn't part of one."""
        topic = self.find_topic(text)
        active = self.state and turn - self.state["turn"] <= config.DISCUSSION_TURNS
        if topic and (ASKS_OPINION.search(text) or GIVES_OPINION.search(text)) and \
                not (active and topic is self.state["topic"]):
            self.state = {"topic": topic, "reasons_used": [], "counters_used": [], "turn": turn, "disagreed": False}
            if GIVES_OPINION.search(text) and not ASKS_OPINION.search(text):
                return self._their_opinion(text)
            return self._start()
        if not active:
            return None
        self.state["turn"] = turn
        if WHY.search(text):
            return self._next_reason("why_reason")
        if YOUR_VIEW.search(text) and not GIVES_OPINION.search(text):
            return self._fill("your_opinion", stance=self.state["topic"]["stance"])
        counter = self._counter(text)
        if counter:
            self.state["disagreed"] = True
            return counter
        if DISAGREE.search(text):
            if self.state["disagreed"]:
                return self._fill("still_disagree")
            self.state["disagreed"] = True
            return self._fill("disagree_generic") + " " + (self._next_reason("more_reasons", quiet=True) or "")
        if AGREE.search(text):
            topic = self.state["topic"]
            more = self._next_reason("you_agree_extra", quiet=True)
            return (random.choice(topic["agree"]) + (" " + more if more else "")).strip()
        if GIVES_OPINION.search(text):
            return self._their_opinion(text)
        return None

    # ---------- her moves ----------

    def _start(self):
        topic = self.state["topic"]
        first = self._next_reason("reason", quiet=True, side="pro")
        return f"{topic['stance']} {first} {random.choice(topic['question'])}"

    def _next_reason(self, line, quiet=False, side=None):
        """Her next reason she hasn't used yet (side: 'pro', 'con' or any)."""
        topic, used = self.state["topic"], self.state["reasons_used"]
        options = [i for i, r in enumerate(topic["reasons"]) if i not in used
                   and (side is None or (side == "con") == bool(CON.match(r)))]
        options = options or [i for i, r in enumerate(topic["reasons"]) if i not in used]
        if not options:
            return None if quiet else self._fill("no_more_reasons")
        used.append(options[0])
        reason = CON.sub("", topic["reasons"][options[0]]).strip()
        return self._fill(line, reason=reason)

    def _counter(self, text):
        """Your argument matches one of her prepared answers ("jobs" -> the jobs answer)."""
        for i, counter in enumerate(self.state["topic"]["counters"]):
            if i not in self.state["counters_used"] and re.search(counter["when"], text, re.IGNORECASE):
                self.state["counters_used"].append(i)
                return counter["reply"]
        return None

    def _their_opinion(self, text):
        """'i think it's mostly good' -> relate it to one of her reasons on the same side."""
        counter = self._counter(text)
        if counter:
            return self._fill("user_opinion_other", counter_or_reason=counter)
        side = "con" if NEGATIVE.search(text) else "pro" if POSITIVE.search(text) else None
        reason = self._next_reason("reason", quiet=True, side=side)
        if reason:
            plain = re.sub(r"^(?:Because|Well,|Mostly because|One reason:)\s*", "", reason).rstrip(".")
            return self._fill("user_opinion_same", reason_cap=plain[0].upper() + plain[1:])
        return self._fill("disagree_generic")

    def _fill(self, key, **values):
        return random.choice(self.lines[key]).format(**values)
