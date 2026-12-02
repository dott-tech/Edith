"""
brain.py - Edith's brain.

How Edith decides what to say (in this order):
1. Pending question: if Edith just asked something ("Want another
   joke?", "Did you mean...?", "What's the answer?"), handle your answer.
2. Trivia: if your sentence almost exactly matches a known trivia
   question, answer it.
3. Two parts: if the message says two things, answer both.
4. Intent: if the classifier is confident AND the second opinion agrees,
   reply for that intent.
5. Trivia again: if the classifier wasn't sure, check whether it's a
   trivia question (with a lower bar).
6. Learning: if the classifier has a decent guess, ask "Did you mean...?".
   If it looks like a question nobody taught her, ask for the answer.
7. Fallback: say "I didn't get that" and log the sentence.

Two helpers make the classifier smarter:
- Second opinion: the classifier always picks SOME intent, even for
  sentences unlike anything it was trained on. So we also measure how
  similar the message is to the closest training example ("closeness").
  A not-so-sure guess is only trusted if the message is also close.
- Context: after Edith asks "How about you?", a mood answer is likely, so
  those intents get a small boost ("expect_next" in intents.json).

All the words Edith says live in data/intents.json and data/knowledge.json.
"""
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

import difflib

import config
import corrections
import language
import skills
import train
import understanding
from composer import Composer, reply_group
from context import Conversation
from discussion import Discussions
from user_profile import Profile
from threads import CELEBRATIONS, EVENTS, SOON, Life
from encyclopedia import ABOUT, DEFINE, PERSONAL, REFERS_BACK, TALKS_TO_HER, WHAT_ABOUT, WHO_DID, Article, Encyclopedia, Shelf, \
    age_at_death, measured, speakable
from knowledge import KnowledgeBase
from learner import Learner
from gpt import Eidith_GPT
from reader import Reader, combine
from replies import LearnedReplies, creative_safe
from conversation_rules import *   # noqa: F401,F403  (the patterns: conversation_rules.py)


@dataclass
class Reply:
    text: str              # what Edith says
    intent: str            # the intent used (or the classifier's best guess)
    confidence: float      # how sure it was (0.0 to 1.0)
    source: str = "intent"   # intent, follow-up, knowledge, learning, asking or fallback
    end_conversation: bool = False   # True when the user said goodbye
    sleep: bool = False              # True: she falls asleep after saying this ("go to sleep", phase 5)
    closeness: float = None          # second opinion: similarity to the nearest training example


class Judge:
    """The GPT judge as one object: judge(message, reply) for one reply, judge.many(message,
    replies) for a whole batch at once (replies.py uses the batch: much faster)."""
    def __init__(self, one, many):
        self.one, self.many = one, many

    def __call__(self, message, reply):
        return self.one(message, reply)


class Brain:
    def __init__(self, memory):
        if not config.MODEL_FILE.exists():
            raise SystemExit("No trained model found. Run:  python train.py")
        self._use_new_model(joblib.load(config.MODEL_FILE))
        self.knowledge = KnowledgeBase(config.KNOWLEDGE_FILE, config.TAUGHT_KNOWLEDGE_FILE)
        self.learner = Learner(on_new_model=self._use_new_model)

        with open(config.INTENTS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        self.intents = {intent["tag"]: intent for intent in data["intents"]}
        self.lines = data["lines"]

        self.memory = memory
        self.user = None          # profile of the person we're talking to
        self.last_said = {}       # last reply used per intent, to avoid repeats
        self.pending = None       # question Edith just asked and is waiting on, if any
        self.turn = 0             # how many messages so far
        self.last_asked_turn = -100   # when Edith last asked "did you mean...?"
        self.expected = set()     # intents likely to come next (context)

        # Intents that need extra code (memory, extracting words) instead of a plain reply
        self.special_handlers = {
            "name": self._handle_name,
            "mood_good": self._handle_mood,
            "mood_bad": self._handle_mood,
            "favorite": self._handle_favorite,
            "hobby": self._handle_hobby,
            "about_me": self._handle_about_me,
            "robot_favorites": self._handle_robot_favorites,
            "likes_question": self._handle_likes,
            "trivia": self._handle_trivia,
            "out_of_scope": self._handle_out_of_scope,
            "math": self._handle_math,
            "coin_flip": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                     result=skills.flip_coin()),
            "dice_roll": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                     result=skills.roll_dice(text)),
            "pick_number": lambda text, tag: self._pick("intent:" + tag, self.intents[tag]["replies"],
                                                       result=skills.pick_number(text)),
            "riddle": self._handle_riddle,
            "good_night": self._handle_goodbye,      # same as goodbye, its own replies
            "music": self._handle_music,
            "story": self._handle_story,
            "would_you_rather": self._handle_would_you_rather,
            "tell_more": self._handle_tell_more,
            "why_question": self._handle_why,
            "change_topic": lambda text, tag: self.say_line("change_topic", suggestion=self._suggest()),
            "repeat": self._handle_repeat,
            "me_too": lambda text, tag: self.say_line(
                "me_too_match" if self.context.topic in ROBOT_OPINIONS else "me_too_general"),
            "study": self._handle_study,
            "good_news": self._handle_good_news,
            "goodbye": self._handle_goodbye,
            # "what can you explain?" -> the reply about explaining, not a random one about jokes
            "help": lambda text, tag: self._pick("intent:" + tag, [r for r in self.intents[tag]["replies"]
                                                                  if not EXPLAIN.search(text) or "explain" in r.lower()]),
            # "this ai stuff got me hooked" -> an AI reply; "i love coding" -> a coding reply
            "coding_ai": lambda text, tag: self._pick("intent:" + tag, [
                r for r in self.intents[tag]["replies"]
                if ("AI" in r) == bool(AI_WORDS.search(text))] or self.intents[tag]["replies"]),
        }
        self.context = Conversation()   # what's happening in THIS conversation (context.py)
        self.composer = Composer(self.lines, self.intents)          # builds sentences (composer.py)
        self.discussions = Discussions()                             # her opinions, for discussions (discussion.py)
        self.learned = LearnedReplies() if config.USE_LEARNED_REPLIES else None   # replies.py
        self.gpt = Eidith_GPT() if config.USE_GPT else None                        # gpt.py (optional)
        self.reader = Reader() if config.USE_READER else None                       # reader.py (optional)
        self.new_gpt = None                      # chat_gpt.py: only in the --newgpt test version
        if config.NEW_GPT:
            from chat_gpt import ChatGPT
            v2 = [config.MODELS_DIR / f"chat_gpt_{part}_v2.pt" for part in ("writer", "picker")]
            self.new_gpt = ChatGPT(*v2) if all(f.exists() for f in v2) else ChatGPT()
            if not self.new_gpt.ready:
                self.new_gpt = None
        self.encyclopedia = (Shelf([config.ENCYCLOPEDIA_FILE, config.FULL_WIKIPEDIA_FILE])   # encyclopedia.py (optional)
                             if config.USE_ENCYCLOPEDIA else None)
        self.special_handlers["how_i_work"] = self._handle_how_i_work
        self.special_handlers["senses"] = self._handle_senses
        self.can_hear = False     # main.py sets this when the microphone works (phase 3)
        self.can_see = False      # main.py sets this when the camera works (phase 6)
        self.last_quick = None    # (line key, turn) of the last one-line answer, for "why?"
        self._judge = Judge(self._gpt_judge, self._gpt_judge_many)   # for learned replies (replies.py)
        self.sees_face = lambda: False   # camera.sees_face: is someone in front of her right now?
        self.last_fact = None     # (question, turn) of the fact she was just taught
        self.quiet = False        # True while answering the first parts of a multi-question message
        self.explaining = None    # her "about me" Article while she explains how she works
        self.special_handlers["creative"] = self._handle_creative
        self.last_exchange = None # your last message and what she did with it (to be corrected)
        self.special_handlers.update({"quiz": self._handle_quiz, "my_fault": self._handle_my_fault,
                                      "conversation_recap": self._handle_recap,
                                      "what_did_you_learn": self._handle_learned})
        self.last_lesson = None   # (message, intent, turn) she just learned, so "no, wrong" can undo it
        self.typed = None         # the message as typed, before spelling fixes
        self.session_turn = 0     # self.turn when this conversation started
        self.her_question = None  # (topic noun, turn): the yes/no question she just asked ("Are you into tech?")
        self.bridge_noun = None   # the topic of the bridge she just added ("you said you love chess...")

    # ---------- Understanding ----------

    def classify(self, text):
        """Return (best_intent, confidence), with the context boost applied."""
        # Lesson memory: exactly what someone taught her ("lol thank you" -> thanks) is
        # known right away, even before the retrained model is ready
        lesson = self.lessons.get(train.same_text(text)) or self.lessons.get(train.same_text(strip_fillers(text)))
        if lesson:
            return lesson, 1.0
        model = self.model                      # (the learner may swap it any time)
        probabilities = model.predict_proba([strip_fillers(text)])[0]   # "alright, whats..." -> "whats..."
        if self.reader and self.reader.ready and config.READER_WEIGHT > 0:
            # Second opinion from the reader (reader.py): her GPT reads word order and
            # what she said just before. The two opinions are averaged.
            read = self.reader.aligned(strip_fillers(text), model.classes_, self.context.last_reply())
            probabilities = combine(probabilities, read, model.classes_, config.READER_WEIGHT)
        if self.expected:
            boost = np.array([config.CONTEXT_BOOST if tag in self.expected else 1.0 for tag in model.classes_])
            probabilities = probabilities * boost
            probabilities /= probabilities.sum()   # make them add up to 1 again
        best = probabilities.argmax()
        if model.classes_[best] == "inappropriate" and not RISKY.search(LIFE_HACK.sub("", text)):
            # "how do i tie a tie" sounds like "how do i steal a car" to the classifier.
            # Without a single risky word it's not a bad request: take the next best guess.
            probabilities = probabilities.copy()
            probabilities[best] = 0
            best = probabilities.argmax()
        return model.classes_[best], float(probabilities[best])

    def closeness(self, text):
        """Second opinion: how similar is `text` to the closest training example? (0..1)"""
        features, vectors = self._index
        cache = self.__dict__.setdefault("_closeness", {})
        if cache.get("model") is not self.model:          # a retrained model: start over
            cache.clear()
            cache["model"] = self.model
        if text not in cache:
            scores = vectors @ normalize(features.transform([text])).T
            cache[text] = float(scores.max()) if scores.nnz else 0.0
        return cache[text]

    def trusts(self, confidence, text):
        """Should Edith act on the classifier's guess? Very sure: yes. Fairly
        sure: only if the message is also close to something she was trained on."""
        if confidence >= config.TRUST_CONFIDENCE:
            return True
        return confidence >= config.CONFIDENCE_THRESHOLD and self.closeness(text) >= config.MIN_CLOSENESS

    def extract_name(self, text, allow_bare=False):
        """Find a name in a sentence. allow_bare=True also accepts just 'Ali'."""
        # "im doctor ahmed", "dr. sara here": the title is not the name -> "Dr. Ahmed"
        titled = TITLED_NAME.search(text)
        if titled and titled.group(2).lower() not in NOT_NAMES:
            return f"{TITLES[titled.group(1).lower().rstrip('.')]} {titled.group(2).capitalize()}"
        for match in list(NAME_PATTERN.finditer(text)) + list(NAME_HERE_PATTERN.finditer(text)):
            word = match.group(1)
            if word.lower() not in NOT_NAMES and word.lower().rstrip(".") not in TITLES:
                return word.capitalize()
        if allow_bare:
            words = re.findall(WORD, text)
            if 1 <= len(words) <= 2 and words[0].lower() not in NOT_NAMES:
                return words[0].capitalize()
        return None

    # ---------- Talking ----------

    def start_session(self, name):
        """Load (or create) this person's memory and return a welcome line."""
        is_new = not self.memory.knows(name)
        self.visitors = getattr(self, "visitors", 0) + 1
        self.user = self.memory.get_or_create(name)
        self.memory.start_visit(self.user)
        self.pending = None
        self.last_exchange = self.last_lesson = None
        self.session_turn = self.turn                 # when this conversation started
        self._log_chat(f"--- {datetime.now():%Y-%m-%d %H:%M} new conversation ---")
        self.context = Conversation()                 # a fresh conversation
        self.context.life = Life(self.user.get("threads"))   # what they told her last time (threads.py)
        self.composer.new_conversation()
        self.discussions.reset()
        self.expected = {"greeting", "how_are_you"}   # people usually start with these

        # Things from LAST time ("how did your exam go?") are asked once, a few messages into
        # this chat (_later_follow_up), never right at hello and never about something said
        # earlier in the same chat (a real chat: "Oh, how are things with your brother?" again and again)
        self.old_threads = list(self.context.life.threads)
        self.later = None
        if is_new:
            return self.say_line("welcome_new")
        saved = self.context.life.threads
        thread = next((t for t in saved if t.kind == "event" and not t.done), None) or (saved[0] if saved else None)
        follow_up = self.user.pop("follow_up", None)
        if thread:
            self.later = ("thread", thread)
        elif follow_up:
            self.memory.save()
            self.later = ("exam", follow_up)
        elif self.user["last_mood_type"] == "bad":
            self.later = ("mood", self.user["last_mood"])
        # Something she learned about you before (a goal, something you love, someone in your life):
        # also later in the chat, not at hello
        if self.later is None and random.random() < config.PROFILE_CALLBACK_CHANCE:
            hook = self._hook()
            if hook:
                self.later = ("hook", hook)
        return self.say_line("welcome_back")

    def end_session(self):
        """Forget who we're talking to (their memory stays saved on disk).
        An upcoming event they mentioned is saved, to ask about next visit."""
        if self.user and self.context.mentions.get("event"):
            self.user["follow_up"] = self.context.mentions["event"]
            self.memory.save()
        if self.user:
            self.user["threads"] = self.context.life.for_next_visit()    # to ask about next time
            self.memory.save()
        self.user = None
        self.pending = None
        self.context = Conversation()

    def respond(self, text):
        self.turn += 1
        full = text                            # safety checks always read ALL of it (a worry can be at the end)
        text = text[:300]                      # a 5,000-letter message is read like its first 300 (never slow)
        self.just_learned = False              # True when this message taught her something (main.py: a sparkle)
        original = text
        text = language.to_trained_name(text)  # "bye Edith" -> "bye eidith", as in her training sentences
        self.said_raw = text                   # exactly as typed, for whole-message slang ("bet", "L")
        # "bruh whats 2+2", "ngl im tired", "im tired bro": the slang around a message isn't its meaning
        if not self.is_slang(text):
            trimmed = SLANG_ION.sub(lambda m: "i don't " + m.group(1), HEY_THEN.sub("", text))
            trimmed = SLANG_END.sub("", SLANG_FILLER.sub("", trimmed)).strip()
            trimmed = re.sub(r"([a-zA-Z])\1{2,}", r"\1", trimmed)      # "robotttt" -> "robot"
            trimmed = re.sub(r"\b(your|ur|my) crat(?:er|or)s?\b", r"\1 creator", trimmed, flags=re.IGNORECASE)   # Whisper: "your crater"
            trimmed = POLITE_START.sub("", trimmed) or trimmed         # "could you kindly tell me who made you"
            text = trimmed or text
            if self.is_slang(text):            # "ngl bet", "bro facts"
                self.said_raw = text
        text = language.normalize(text)        # "wyd" -> "what are you doing", "sooo" -> "so"
        self.typed = text                      # as typed (for facts people teach her: "zorb city" stays)
        text = self._spelling(text)            # "artificial intelegince" -> "artificial intelligence"
        self.slang_turn_text = text            # (a rewritten message isn't slang all over again)
        whole = language.normalize(full[:4000])   # the whole message, for the safety checks
        if CRISIS.search(original) or CRISIS.search(text) or CRISIS.search(full) or CRISIS.search(whole):
            # Safety first: never a joke, never "did you mean", never a guess
            self.pending = None
            reply = self._run_intent("crisis", text, 1.0, source="safety")
            self.context.mentions["crisis"] = self.turn       # gentle for the next messages (_sad_moment)
        elif any(BEING_HURT.search(t) for t in (original, text, full, whole)):
            # "my dad hits me": never "Aww, family", a question about it, or a joke
            self.pending = None
            reply = Reply(self.say_line("being_hurt"), "crisis", 1.0, "safety")
            self.context.mentions["crisis"] = self.turn       # gentle for the next messages too
        elif HARMFUL_REQUEST.search(original) or HARMFUL_REQUEST.search(text) or HARMFUL_REQUEST.search(whole) \
                or HARMFUL_EXTRA.search(whole):
            self.pending = None                # "help me bully...", "how do i make a bomb": a polite no
            reply = self._run_intent("inappropriate", text, 1.0, source="safety")
        else:
            # "she's so annoying" -> "my sister is so annoying" (threads.py), unless "it"
            # belongs to something else right now (the encyclopedia article, the joke...)
            assumed = None
            if self.context.topic not in PRONOUNS_TAKEN and not WEATHER.search(text):
                text, assumed = self.context.life.resolve(text, self.turn)
            reply = self._decide(text)
            if assumed and reply.source in ("intent", "reaction", "compound", "learned-reply") \
                    and not reply.text.lower().startswith(("your ", "oh, your")):
                reply.text = self.say_line("thread_prefix", label=assumed.label) + " " + reply.text
            # Sentence building: opener + answer + callback/follow-up question.
            # Not when she already asked something ("Want a joke?"): one question at a time.
            if reply.source == "intent" and reply.intent in COMPOSE_INTENTS and not self.pending:
                reply.text = self.composer.build(reply.text, reply.intent, text, self.user,
                                                 self.context.mentions, self.say_line)
        # --newgpt: when she was unsure what to say to a statement, the whole-chat GPT tries
        if self.new_gpt is not None:
            self._try_new_gpt(original, text, reply)
        # Heard through the microphone and not understood: Whisper may have misheard, so she asks
        # again instead of repeating the garbled words back ("Your joy the h-? Ugh, that's not fun")
        if getattr(self, "by_voice", False) and reply.source != "safety" and (
                CUT_OFF.search(original) or (reply.source in ("reaction", "fallback") and reply.confidence < 0.45 and not self._sad_moment())):
            reply.text, reply.source = self.say_line("didnt_catch"), "fallback"
        # She never swears out loud: not by echoing you, reading a definition, or saying a rude name
        if PROFANE.search(reply.text) and (reply.source not in ("encyclopedia", "knowledge") or PROFANE.search(full[:4000])):
            reply.text = self.say_line("clean_vent" if re.search(r"\bmy\b", original, re.IGNORECASE) else "clean_reply")
            self.pending = None
        reply.closeness = self.closeness(text)
        if reply.source == "knowledge":
            self._remember_subject(text)                 # (also when the answer came through a correction)
        if reply.source == "encyclopedia" and self.context.subject is not None:   # for "what did we talk about?"
            articles = self.context.mentions.setdefault("articles", [])
            if self.context.subject.title not in articles:
                articles.append(self.context.subject.title)
        # the exact same reply twice in a row (same question again): say so, like a person would
        if self.last_exchange and reply.text == self.last_exchange.get("reply") and reply.source in ("knowledge", "intent", "encyclopedia")                 and not reply.text.startswith(tuple(self.lines["said_again"])):
            reply.text = self.say_line("said_again") + " " + reply.text
        self.last_exchange = {"text": text, "intent": reply.intent, "source": reply.source,
                              "reply": reply.text, "turn": self.turn}
        self._keep_threads(text, reply)
        # Getting to know you (user_profile.py): every message teaches her a bit more about you
        if self.user and reply.source != "safety" and reply.intent != "forget_me" and not PROFANE.search(full[:4000]):
            learned = Profile(self.user).learn(original, reply.intent.split(" + ")[-1], self.composer.feeling(text))
            self.memory.save()
            # A weak "Ooh, tell me more!" to something important you shared -> show she got it
            goal = next((x[6:] for x in learned if x.startswith("goal: ")), None)
            if goal and reply.source in ("reaction", "fallback", "learned-reply"):
                reply.text = self.say_line("learned_goal", goal=goal)
        # Remember this exchange (topic, things mentioned) for the rest of the conversation
        self.context.add(text, reply.intent if reply.source not in ("fallback", "asking") else reply.source,
                         reply.text)
        # The chat is stalling ("ok", "lol nice", "yeah"...): she connects to a new topic,
        # preferably something she knows about you ("you said you love chess...")
        bridge = self._bridge(reply)
        if bridge:
            reply.text += " " + bridge
        self._note_question(reply, bridge)
        if config.EVENT_MODE and reply.source != "safety" and reply.intent not in HONEST_ABOUT_MEMORY:
            reply.text = no_memory_promises(reply.text)
        elif config.EVENT_MODE and reply.intent == "how_i_work":   # (how she works is true, "I learn from you" isn't today)
            reply.text = no_memory_promises(reply.text, LEARNS_FROM_YOU)
        reply.text = language.to_shown_name(reply.text)
        self._log_chat(f"you: {original}\n    edith: {reply.text}   [{reply.intent} {reply.source}]")
        # Context for the next message: which intents does this reply make likely?
        last_intent = reply.intent.split(" + ")[-1]
        self.expected = set(self.intents.get(last_intent, {}).get("expect_next", []))
        # Conversations tend to stay on topic: "i have an exam" -> "wish me luck"
        if self.context.topic in LIFE_TOPICS:
            self.expected.add(self.context.topic)
        return reply

    def _try_new_gpt(self, original, text, reply):
        """The --newgpt test version: her brain's unsure replies to a STATEMENT ("Ooh, tell me more!")
        are replaced by the whole-chat GPT's best draft, if one passes every check. Everything else
        (safety, questions, facts, games, questions about her, sad or heavy moments) stays as it was."""
        mentions = self.context.mentions
        if reply.source not in ("reaction", "learned-reply") or self.pending or self._sad_moment() \
                or looks_like_question(text) or "?" in original or len(strip_fillers(text).split()) < 3 \
                or TALKS_TO_HER.search(text) or ABOUT_HER_WORDS.search(text) or CRISIS.search(original) \
                or any(k in mentions for k in ("grief", "crisis", "life_heavy", "mood_bad", "bad_event")) \
                or understanding.grief(text) or self.composer.feeling(text) == "negative":
            return
        turns = []
        for said, _, answer in self.context.turns[-8:]:
            turns += [(said, False), (answer, True)]
        mood = self.composer.feeling(text)

        def accept(draft):
            return creative_safe(draft) and not PROFANE.search(draft) and not MADE_UP_LIFE.search(draft) \
                and self.composer.feeling(draft) != ("negative" if mood == "positive" else "positive" if mood == "negative" else "-")

        thoughts = self.new_gpt.think(turns + [(text, False)], accept)
        if thoughts.reply:
            reply.text, reply.source = thoughts.reply, "new-gpt"

    def _spelling(self, text):
        """Typos fixed, but only if that helps: she reads both versions and keeps the
        corrected one when she's at least as sure what it means. So 'whats is a for loop'
        and 'intelegince' get fixed, while a name or a word she can't fix stays as typed."""
        keep = [self.user["name"]] if self.user else []
        fixed = language.correct_spelling(text, keep=keep)
        if fixed.lower() == text.lower():
            return text
        if self.classify(fixed)[1] >= self.classify(text)[1] - 0.02:
            return fixed
        return text

    def _decide(self, text):
        intent, confidence = self.classify(text)
        if intent == "crisis" and HARMLESS_DEATH.search(text):     # "my feet are killing me", "to die for"
            intent, confidence = "acknowledge", 0.3
        sure = self.trusts(confidence, text)
        # A question about HER whose best guess is "how I work" ("what would you improve in the
        # future?"): explaining herself is always a safe answer, "did you mean...?" never is
        if intent == "how_i_work" and confidence >= config.ASK_THRESHOLD and ABOUT_HER_WORDS.search(text) \
                and looks_like_question(text):
            sure = True
        # Ending the conversation by mistake is the worst error ("my friend is moving
        # away" is NOT "my friend wants to talk"), so it needs extra confidence
        if intent in ENDS_CONVERSATION and confidence < config.ENDING_CONFIDENCE:
            sure = False

        # 1. Edith asked something last turn: is this the answer?
        #    (A question only waits for one answer, then it's forgotten.)
        pending, self.pending = self.pending, None

        # 0. Right after learning something: "no, that's wrong" = forget it again
        if self.last_fact and self.turn - self.last_fact[1] == 1 and UNDO.search(text.strip()):
            question, self.last_fact = self.last_fact[0], None
            if self.knowledge.forget(question):
                return Reply(self.say_line("fact_forgotten"), "no", 1.0, "learning")
        if self.last_lesson and self.turn - self.last_lesson[2] == 1 and UNDO.search(text.strip()) \
                and not (pending and pending["type"] == "follow_up"):
            said, self.last_lesson = self.last_lesson[0], None
            self.learner.unlearn(said)
            self.lessons.pop(train.same_text(said), None)
            return Reply(self.say_line("lesson_forgotten"), "no", 1.0, "learning")

        # 0b. You're correcting her: "no, I meant the planet", "that's not what I asked",
        #     "I was joking", "you should've said...". This comes BEFORE her own question
        #     ("Should I keep going?" -> "no not that, tell me about tigers") (corrections.py)
        # "forget me": delete everything about you (after a yes)
        if FORGET_ME.search(text):
            self.pending = {"type": "forget_me"}
            return Reply(self.say_line("forget_ask"), "forget_me", 1.0, "understanding")
        if pending and pending["type"] == "forget_me":
            if yes_or_no(text, intent, sure) == "yes":
                self._chat_log_file().unlink(missing_ok=True)       # the chat log goes too
                self.memory.forget(self.user["name"])
                return Reply(self.say_line("forget_done"), "forget_me", 1.0, "understanding", end_conversation=True)
            return Reply(self.say_line("forget_cancel"), "forget_me", 1.0, "understanding")

        # "stop it with these tech questions": no more questions about that topic, ever
        stop = STOP_TOPIC.search(text)
        topic = re.sub(r"\s+(?:questions?|stuff|talk|things?|topics?)$", "", stop.group(1).lower()) if stop else None
        if topic and topic not in ("me", "you", "it", "that", "this", "them", "questions", "asking"):
            topic = self._real_topic(topic)                        # "tch" -> "tech"
            self.context.mentions.setdefault("muted", []).append(topic)
            if self.user and topic not in self.user.setdefault("quiet_topics", []):
                self.user["quiet_topics"].append(topic)           # saved: not next time either
                self.memory.save()
            return Reply(self.say_line("topic_muted", topic=topic), "change_topic", 1.0, "understanding")

        # She asked for a name and got a bare word: that's the name
        if pending and pending.get("type") == "name":
            name = self.extract_name(text) or (self.extract_name(text, allow_bare=True) if len(text.split()) <= 2 and not self.is_slang(text) else None)
            if name and not PROFANE.search(name):
                return self._run_intent("name", f"my name is {name}", 1.0)
        # In a game, and they just moved on ("what time is it" is not a guess for the riddle)
        if pending and pending.get("type") in ("riddle", "quiz", "would_you_rather") and self._left_the_game(text, pending):
            return self._leave_offer(pending, text)
        reply = self._run_on(text, pending)
        if reply:
            return reply
        reply = self._flow_moves(text, pending)
        if reply:
            return reply
        reply = self._quick_moves(text, pending)
        if reply:
            return reply
        if ORDINAL.search(text) and not (pending and pending.get("type") in ("riddle", "quiz", "teach")):
            numbered = self._numbered_questions(text)             # "first ..., second ...": any length
            if numbered:
                return numbered
        if len(text.split()) >= LONG_MESSAGE_WORDS and not (pending and pending.get("type") in ("riddle", "quiz", "teach")):
            reply = self._long_message(text)
            if reply:
                return reply
        if self._sad_moment() and not looks_like_question(text) and intent not in NOT_IN_SAD_MOMENT \
                and not REQUEST_START.match(text) \
                and len(strip_fillers(text).split()) >= 3 and not (pending and pending.get("type") in ("riddle", "quiz")) \
                and not CRISIS.search(text):
            return Reply(self._react(text, "negative"), intent, confidence, "reaction")

        # "idk the story" is not a request for a story
        if intent == "story" and not STORY_REQUEST.search(text) and not (pending and pending.get("type") == "follow_up"):
            return Reply(self._react(text), "acknowledge", confidence, "reaction")

        # A weak guess of "crisis" ("am i wasting...") is never "are you hurting yourself, right?":
        # she just checks on you, kindly. (The real crisis words were already caught in respond.)
        if intent == "crisis" and not sure and confidence >= 0.4:
            self.context.mentions["life_heavy"] = self.turn
            return Reply(self.say_line("soft_check"), "mood_bad", confidence, "understanding")

        correction = corrections.read(text)
        # "no lets play would you rather" right after her offer ("Another one?") or during a
        # game: you're saying no to HER OFFER and picking something new, not correcting her
        # ("Got it, scratch that!" sounded like she had misunderstood)
        if correction and correction.kind == "instead" and pending and pending["type"] in CORRECTION_BEATS | GAMES \
                and correction.rest.strip():
            return self._leave_offer(pending, correction.rest)
        # "enough quiz, tell me a joke" / "stop the quiz lets talk about football" in the middle
        # of a question or after "Another one?": a new request, not a (wrong) answer
        if pending and pending["type"] in ("quiz", "riddle", "follow_up") and MOVING_ON.search(text) \
                and yes_or_no(text, intent, sure) != "yes" and not self._answers_game(pending, text):
            return self._leave_offer(pending, LEAVE_GAME.sub("", text).strip() or text)
        if correction and (not pending or pending["type"] in CORRECTION_BEATS
                           or (correction.kind == "instead" and pending["type"] in GAMES)):   # riddle -> "nope, a story instead"
            reply = self._correction(correction, self._previous())
            if reply:
                return reply

        # 0c. You're annoyed with HER ("i just told you...", "you're not listening"):
        #     say sorry, and prove you were heard by saying back what you told her
        # ("how do i improve you, im lost" is asking for help, not a complaint)
        if understanding.frustrated(text) and not re.search(r"\bhow (?:do|can|should) i\b", text, re.IGNORECASE):
            return self._repair(text)

        # 1. Edith asked something last turn: is this the answer?
        #    (A question only waits for one answer, then it's forgotten.)
        if pending:
            reply = self._answer_pending(pending, text, intent, confidence, sure)
            if reply:
                return reply
            # it wasn't an answer to her question: maybe a correction after all
            # ("did you mean...?" -> "i was being sarcastic")
            if correction and pending["type"] not in CORRECTION_BEATS:
                reply = self._correction(correction, self._previous())
                if reply:
                    return reply
        # 1x. A short answer to the yes/no question she just asked: "Are you into tech
        #     stuff?" -> "hell yeah" means yes, you're into TECH (not "What's your favorite food?")
        reply = self._answer_her_question(text, intent, confidence, sure)
        if reply:
            return reply
        # 1y. About what she JUST said: "what does that mean" after a joke, "it didn't"
        #     (land), "nah im shy" after "tell me more"
        reply = self._about_her_last_line(text)
        if reply:
            return reply
        # "yeah im done": goodbye (only when she isn't waiting on an answer: "did you finish?" -> "im done")
        if DONE_TALKING.match(text.strip()) and not pending:
            return self._run_intent("goodbye", text, 1.0)
        # "skip!" with nothing to skip
        if text.lower().strip(" .!?") in NOTHING_TO_SKIP:
            return Reply(self.say_line("skip_nothing"), "no", 1.0, "intent")
        # "just 30%?" about something she just said ("...boosted my mood by 30 percent")
        echo = JUST_ECHO.match(text.strip())
        last = (self.context.last_reply() or "").lower()
        if echo and echo.group(1) and re.sub(r"[%?!.\s]|percent", "", echo.group(1).lower()) in last.replace(" percent", ""):
            return Reply(self.say_line("just_that"), "teasing", 1.0, "intent")

        # 1. (b) Replies that need the WHOLE conversation, not just this message:
        #    grief, "let's talk about X", how an event went ("my exam didn't go well")
        reply = self._age_at_death(text) or self._conversation_moves(text, intent, confidence, sure)
        if reply:
            return reply
        # 1z. The next question about the subject you're already talking about
        reply = self._about_subject(text)
        if reply:
            return reply

        # 1a. A message that continues the last one: "i have an exam" -> "tomorrow" -> "in physics"
        continued = self.context.life.continue_last(text, self.turn)
        if continued:
            return self._continue_thread(*continued)

        # 1b. A sum ("what is one plus one"): calculate it, whatever the classifier says
        if skills.is_math_question(text):
            return self._run_intent("math", text, 1.0)

        # 1c. Several questions in one message: "what's 2+2, and who was einstein?"
        reply = self._answer_questions(text)
        if reply:
            return reply

        # 1d. "i'm not tired at all": a feeling you DON'T have isn't bad news
        feeling = language.negated_feeling(text)
        if feeling:
            return self._not_bad(feeling)

        # 1d2. "i'm so nervous" right after talking about an exam: say the assumption out
        #      loud ("Nervous about your exam?") instead of a generic reply or "did you mean"
        guess = self.context.life.assume(text, self.turn)
        if guess and (not sure or intent in ("mood_bad", "mood_good", "bored", "good_news")):
            return self._assume(*guess, confidence)

        # 1e. Two clauses, one point: "my day was bad BUT talking to you helps"
        reply = self._compound(text)
        if reply:
            return reply

        # 2a. "how far is IT from the sun?" while talking about Mercury: "it" is Mercury,
        #     so this comes before her trivia list (which knows Earth's distance)
        if self.context.topic in ("encyclopedia", "knowledge") and self.context.subject is not None \
                and REFERS_BACK.search(text):
            # "how far is it?" -> "how far is the moon?": her own trivia answer first, if she has one
            named = re.sub(r"\b(?:it|its|he|she|they|him|her)\b", self.context.subject.title.lower(), text,
                           flags=re.IGNORECASE)
            answer, score, teacher, _ = self._search_trivia(named)
            said_before = self.context.turns and answer in (self.context.turns[-1][2] or "")
            if score >= config.KNOWLEDGE_STRONG_MATCH and not said_before:   # (not the same answer twice)
                return self._trivia_reply(answer, score, teacher)
            reply = self._look_up(text, intent, confidence, sure)
            if reply:
                return reply

        # 2. Near-exact trivia match
        answer, score, teacher, new_words = self._search_trivia(text)
        one_word_topic = sure and intent in TOPIC_NOUNS and len(text.split()) == 1   # "coding": a topic, not "what is coding?"
        # "what programming language are you written in" is about HER, not "what is programming?"
        about_her = sure and intent in ("how_i_work", "creator", "who_are_you", "made_you")
        if score >= config.KNOWLEDGE_STRONG_MATCH and not (sure and intent in ENDS_CONVERSATION) and not one_word_topic \
                and not (about_her and score < 0.95):
            self._remember_subject(text)                         # "tell me about the moon" -> then "how far is it?"
            return self._trivia_reply(answer, score, teacher)    # ("sweet dreams" is good night, not "why do we dream")

        # 2b. Looking something up: "tell me about saturn", "how big is it?", "what about mars?"
        reply = self._look_up(text, intent, confidence, sure)
        if reply:
            return reply

        # 3. Two things in one message? ("im good, what should we talk about")
        reply = self._respond_to_parts(text, whole_is_clear=sure)
        if reply:
            return reply

        # 4. Confident intent. For a statement about your life ("my phone fell in
        #    water" -> tech), a closely matching human reply is more specific than
        #    the general topic reply, so it gets the first chance.
        if sure:
            # "i like tech a lot" -> about liking tech, not a random tech reply ("Robots taking over?")
            if intent in TOPIC_NOUNS and I_LIKE.match(text.strip()) and len(text.split()) <= 6:
                return Reply(self.say_line("you_like_topic", noun=TOPIC_NOUNS[intent]), intent, confidence, "understanding")
            statement = not looks_like_question(text) and len(text.split()) >= 3
            if intent in LIFE_TOPICS and statement and self.learned:
                # (overriding a confident topic reply: the strict no-new-subject rule, no GPT judge)
                human_reply, similarity = self.learned.find(text, before=self.context.last_reply())
                if human_reply and similarity >= config.LEARNED_REPLY_STRONG:
                    return Reply(human_reply, intent, similarity, "learned-reply")
            # A statement about your life ("i'm going to the gym") that only loosely
            # fits a topic gets a mood-matching reaction instead of a topic reply that
            # might not fit ("A trip! Take me with you."). Out-of-scope was trained on
            # REQUESTS ("book me a flight"), so it never answers a statement.
            if statement and PERSONAL_STATEMENT.match(text.strip()) and intent not in KEEP_HANDLER:
                loose_topic = intent in LIFE_TOPICS | {"friendship"} and confidence < config.PERSONAL_TOPIC_CONFIDENCE \
                    and intent not in SAD_TOPICS \
                    and not I_LIKE.match(text.strip())          # "i like tech a lot" IS about tech
                if loose_topic or intent == "out_of_scope":
                    return Reply(self._react(text), intent, confidence, "reaction")
            return self._run_intent(intent, text, confidence)

        # 5. Not sure what it is, maybe it's trivia. But if the question has
        #    words no stored question has, a "pretty close" match is likely wrong.
        # ("are you ai?" looks 73% like "what is ai?", but it's about HER)
        if score >= config.KNOWLEDGE_MATCH and not new_words and not TALKS_TO_HER.search(text):
            return self._trivia_reply(answer, score, teacher)

        # 6. Learning: ask the human instead of giving up, but not too often
        #    (being asked "did you mean...?" every message gets annoying fast)
        # Some guesses are safe to act on even when unsure, because the reply is
        # harmless: "that's not something I can do" or "I stay out of politics"
        personal = PERSONAL_STATEMENT.match(text.strip()) and not looks_like_question(text)
        if intent in SAFE_TO_GUESS and confidence >= config.ASK_THRESHOLD and not personal:
            return self._run_intent(intent, text, confidence)

        self._log_unknown(text, intent, confidence)
        # Something she has no intent for, like "my car broke down" (a statement,
        # not a question): reply like a human did in a real conversation (replies.py)
        statement = not looks_like_question(text) and len(text.split()) >= 3
        if statement and self.learned:
            human_reply, similarity = self.learned.find(text, judge=self._judge, before=self.context.last_reply())
            if human_reply and similarity >= config.LEARNED_REPLY_MIN:
                return Reply(human_reply, intent, similarity, "learned-reply")

        # "did you mean...?" needs something to mean: not for "hmm okay then"
        rested = self.turn - self.last_asked_turn > config.ASK_COOLDOWN and len(strip_fillers(text).split()) > 1
        # An unsure "crisis" guess in a HAPPY moment ("i've wanted this since i was a kid",
        # right after good news) isn't a crisis. (Real crisis words are caught by the CRISIS
        # rule before anything else, so this only skips the classifier's unsure guess.)
        happy_moment = self.composer.feeling(text) == "positive" or \
            (self.context.turns and self.context.turns[-1][1] in ("good_news", "mood_good"))
        if intent == "crisis" and happy_moment:
            rested = False
        # Right after good news, more about it ("i've wanted this since i was a kid") gets a
        # happy reaction (step 7), never "are you talking about a crush?"
        if happy_moment and statement and self.composer.feeling(text) != "negative":
            rested = False
        # ...and in a sad moment, more about it ("idk he just didnt reply") gets sympathy,
        # never "are you telling me you feel lonely?"
        if statement and self.context.mentions.get("mood_bad") and self.composer.feeling(text) != "positive":
            rested = False
        if intent == "laugh" and len(strip_fillers(text).split()) > 2:
            rested = False                  # "cant even walk lol": news with a laugh, not "are you laughing?"
        # "idk that people are horrible": nothing about HER, so never "are you being mean to me?"
        if intent in ("insult", "teasing", "compliment") and not ABOUT_HER_WORDS.search(text):
            rested = False
        if rested and self.learner.can_teach(self.user):
            if confidence >= config.ASK_THRESHOLD and intent not in NEVER_CONFIRM:
                self.pending = {"type": "confirm", "text": text, "tag": intent}
                self.last_asked_turn = self.turn
                description = self.intents[intent]["description"]
                return Reply(self.say_line("confirm_ask", description=description),
                             intent, confidence, "asking")
            if looks_like_question(text):
                self.pending = {"type": "teach", "question": text}
                self.last_asked_turn = self.turn
                return Reply(self.say_line("teach_ask"), intent, confidence, "asking")

        # 7. A statement she didn't understand: build a safe, mood-matching reaction
        #    ("Oh no. That sounds rough. What happened?") instead of "I didn't get that".
        #    But a remark about HER ("you think you're funny huh") isn't news about your
        #    life: "that sounds great, tell me more!" would make no sense.
        if statement and len(strip_fillers(text).split()) <= 1:
            return Reply(self.say_line("fallback_short"), intent, confidence, "fallback")   # "hmm okay then"
        if statement and ABOUT_HER.match(strip_fillers(text)):
            return Reply(self.say_line("about_her_unsure"), intent, confidence, "reaction")
        if statement:
            # right after good news, more about it is still good ("i've wanted this since i was a kid")
            mood = "positive" if happy_moment and self.composer.feeling(text) != "negative" else None
            return Reply(self._react(text, mood), intent, confidence, "reaction")

        # 8. Give up politely. A short remark ("hmm okay then") isn't a question she
        #    failed: a light reply keeps the conversation going
        if len(text.split()) <= 3 and not looks_like_question(text):
            return Reply(self.say_line("fallback_short"), intent, confidence, "fallback")
        return Reply(self.say_line("fallback"), intent, confidence, "fallback")

    # ---------- Following the whole conversation (understanding.py + threads.py) ----------

    def _conversation_moves(self, text, intent, confidence, sure):
        """Replies that need the WHOLE conversation, not just this one message:
        - someone died: always gentle (and the next few replies too)
        - "let's talk about geometry": start that topic
        - an event's result: "my exam didn't go well" -> sorry about YOUR EXAM
        - "i had an exam today" (past, no result yet) -> "How did it go?"
        - "my sister is getting married" -> a celebration
        - a short sad reply ("shitty") right after bad news -> still about that news
        Returns None if none of these fits."""
        in_grief = self.turn - self.context.mentions.get("grief", -99) <= 4
        if understanding.grief(text) or in_grief:             # "my brother died": him, not "them"
            if GRIEF_HE.search(text):
                self.context.mentions["grief_who"] = ("he", "him")
            elif GRIEF_SHE.search(text):
                self.context.mentions["grief_who"] = ("she", "her")
        they, them = self.context.mentions.get("grief_who", ("they", "them"))
        if in_grief and GRIEF_POINT.search(text):             # never a cheerful or a generic reply to this
            self.context.mentions["grief"] = self.turn
            self.context.mentions["life_heavy"] = self.turn
            return Reply(self.say_line("grief_point"), "grief", 1.0, "understanding")
        if understanding.grief(text):
            self.context.mentions["grief"] = self.turn
            return Reply(self.say_line("grief") + " " + self.say_line("grief_ask", they=they, them=them), "grief", 1.0, "understanding")
        if in_grief and not looks_like_question(text):
            if intent == "thanks":
                return Reply(self.say_line("grief_thanks"), "thanks", 1.0, "understanding")
            if GRIEF_OK.match(text):                          # "i think im good": never "that sounds lovely"
                return Reply(self.say_line("grief_ok"), "grief", 1.0, "understanding")
            if GRIEF_QUIET.match(text):
                return Reply(self.say_line("grief_quiet"), "grief", 1.0, "understanding")
            if intent not in ENDS_CONVERSATION:      # "he was really kind": a memory, never "That's great!"
                return Reply(self.say_line("grief_follow", they=they, them=them), "grief", 1.0, "understanding")

        # "do you remember my sister?" -> what she knows about you (user_profile.py)
        match = REMEMBER.match(text)
        if match and self.user and not re.search(r"\bname\b", text, re.IGNORECASE):
            return self._remember(match.group(1))

        # A discussion: "what do you think about AI?" -> "but it takes jobs" -> "why?" (discussion.py)
        said = self.discussions.reply(text, self.turn)
        if said:
            return Reply(said, "discussion", 1.0, "understanding")

        subject = understanding.talk_about(text)
        if subject:
            return self._talk_about(subject, confidence)

        happened = understanding.outcome(text)
        # Right after she asked "How did it go?", a short answer is ABOUT that event even
        # without its name: "shitty" = it went badly, "it was a robot like you" = more about it
        just_asked = bool(self.context.turns) and self.context.turns[-1][1] == "event" and not looks_like_question(text)
        feeling = self.composer.feeling(text) if just_asked else None
        if just_asked and not happened and len(strip_fillers(text).split()) <= 4 and feeling != "neutral":
            happened = "bad" if feeling == "negative" else "good"
        event, named = self._event_for(text, happened)
        if event and happened:
            event.done, event.outcome, event.turn = True, happened, self.turn
            self.context.mentions.pop("event", None)        # no "good luck on your exam" at goodbye
            label = event.label
            if happened == "bad":
                self.context.mentions["bad_event"] = (label, self.turn)
                text_out = self._say_label("event_bad", label) + " " + self.say_line("event_bad_ask")
                return Reply(text_out, "bad_news", 1.0, "understanding")
            text_out = self._say_label("event_good", label) + " " + self.say_line("event_good_ask")
            return Reply(text_out, "good_news", 1.0, "understanding")
        if event and named and not looks_like_question(text):
            if event.asked and (event.done or event.outcome):
                # more about an event we already talked about: "the wedding is in baghdad"
                clause = next((c for c in re.split(r"[.!?]+|,\s*", text) if event.name.split()[-1] in c.lower()), text)
                said = understanding.echo(clause.strip())
                if said:
                    mood = "positive" if event.name in CELEBRATIONS or event.outcome == "good" else self.composer.feeling(text)
                    return Reply(self.say_line("react_echo_" + mood, echo=said), "event", 1.0, "understanding")
                return None
            if understanding.tense(text) == "past" and not event.outcome and not event.asked:
                event.done, event.asked, event.turn = True, True, self.turn
                self.context.mentions.pop("event", None)
                self.context.mentions["asked_about"] = event.name
                self.expected = {"good_news", "mood_bad", "mood_good", "yes", "no"}
                return Reply(self._say_label("event_how_did_it_go", event.label), "event", 1.0, "understanding")
            if event.name in CELEBRATIONS and self.composer.feeling(text) != "negative" and not event.asked:
                event.asked, event.done = True, True
                # "its my birthday NEXT WEEK": she knows when, so not "When is it?"
                ask = "event_celebration_plan" if event.details.get("when") or SAYS_WHEN.search(text) \
                    else "event_celebration_ask"
                text_out = self._say_label("event_celebration", event.label) + " " + self.say_line(ask)
                return Reply(text_out, "good_news", 1.0, "understanding")

        if just_asked and not sure:                       # "it was a robot like you" -> "It was a robot like me? That's so cool!"
            said = understanding.echo(text)
            if said:
                return Reply(self.say_line("react_echo_" + feeling, echo=said), "event", 1.0, "understanding")
        # "shitty" / "not good" / "i feel terrible" right after bad news: it's about that news
        bad = self.context.mentions.get("bad_event")
        if bad and self.turn - bad[1] <= 3 and len(strip_fillers(text).split()) <= 5 \
                and self.composer.feeling(text) == "negative" and not looks_like_question(text):
            return Reply(self._say_label("event_bad_again", bad[0]), "mood_bad", 1.0, "understanding")
        return None

    def _chat_log_file(self):
        name = re.sub(r"[^\w-]", "_", self.user["name"].lower()) if self.user else "unknown"
        return config.CHAT_LOG_DIR / f"{name}.txt"

    def _log_chat(self, line):
        """Keep the conversation in data/chat_logs/<name>.txt (on this laptop only), so real
        chats where she messed up can become tests. A full disk never stops her talking."""
        if not (config.SAVE_CHAT_LOG and self.user):
            return
        try:
            config.CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(self._chat_log_file(), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _note_question(self, reply, bridge=None):
        """Remember a yes/no question she just asked about a topic ("Are you into tech
        stuff?"), so a short "hell yeah" / "nah" / "kind of" next is read as its answer."""
        self.her_question = None
        if self.pending:
            return
        if YESNO_QUESTION.search(reply.text):
            noun = self.bridge_noun if bridge else TOPIC_NOUNS.get(reply.intent.split(" + ")[-1])
            if noun:
                self.her_question = (noun, self.turn, None)
            return
        asked = OPEN_QUESTION.search(reply.text)       # "What do you like building?"
        if asked:
            self.her_question = (None, self.turn, asked.group(1))

    def _capital(self, text):
        """Every country's capital (data/capitals.json). Her own fun line if she has one."""
        asked = CAPITAL_ASK.search(text)
        if not asked and self.context.mentions.get("capital_asked") == self.turn - 1:
            asked = AND_COUNTRY.match(text)               # "capital of iraq" -> "and japan"
        if not asked:
            return None
        if not hasattr(self, "_capitals"):
            self._capitals = json.load(open(config.DATA_DIR / "capitals.json", encoding="utf-8"))
        country = asked.group(1).strip().lower()
        city = self._capitals.get(country)
        if not city:
            return None
        self.context.mentions["capital_asked"] = self.turn
        answer, score, teacher, _ = self._search_trivia(f"what is the capital of {country}")
        if score >= config.KNOWLEDGE_STRONG_MATCH and city.lower() in str(answer).lower():
            return self._trivia_reply(answer, score, teacher)
        place = country.upper() if len(country) <= 3 else country.title()
        return Reply(self.say_line("capital_is", city=city, country=place), "knowledge", 1.0, "knowledge")

    def _left_the_game(self, text, pending):
        """Is this message still about her riddle / quiz / would-you-rather, or a new subject?"""
        low = text.lower()
        item = pending.get("riddle") or pending.get("question") or pending.get("item") or {}
        if any(str(a).lower() in low for a in item.get("answers", [])):
            return False
        if pending["type"] == "would_you_rather":          # a word from one of the two choices = an answer
            options = set(re.findall(r"[a-z]+", item.get("q", "").lower())) - PLAIN_WORDS
            if options & set(re.findall(r"[a-z]+", low)) and not NEW_REQUEST.match(text):   # ("do you like pizza": a new question)
                return False
        if QUIT_THE_GAME.match(text):
            return True
        if GAME_STILL.search(text):
            return False
        if NEW_REQUEST.match(text):
            return True
        return bool(MY_NEWS.match(text) and len(text.split()) >= 3 and not GAME_GUESS.match(text))

    def _run_on(self, text, pending):
        """Several things in one message, no numbers: "whats 2+2 and who made you",
        "i love pizza whats your favorite food", "tell me a joke then a riddle". Answers each."""
        if getattr(self, "_in_run_on", False) or (pending and pending.get("type") != "follow_up"):
            return None
        words = len(text.split())
        if words < 5 or words > 24 or self.composer.feeling(text) == "negative":
            return None                                # (a hard message is read whole, never in pieces)
        two = THEN_ANOTHER.match(text)
        if two:
            parts = [f"{two.group(1)} {two.group(2)}".strip(), f"{two.group(1).strip()} {two.group(3)}"]
        else:
            parts = [p for chunk in RUN_ON_JOIN.split(text) for p in (RUN_ON_ASKS.split(chunk) if MY_NEWS.match(chunk) else [chunk])]
        parts = [p.strip(" ,.;") for p in parts if p.strip(" ,.;")]
        if not 2 <= len(parts) <= 4 or any(len(p.split()) < 2 for p in parts) or any(ASKS_MYSELF.search(p) for p in parts) \
                or NOT_A_QUESTION_FIRST.match(parts[0]):       # "no thanks, tell me a fact": one request, not two
            return None
        self._in_run_on, answers = True, []
        try:
            for part in parts:
                self.pending = None
                answer = self._decide(part)
                if answer.source not in ("fallback", "asking"):
                    answers.append(answer)
                if answer.end_conversation:
                    break
        finally:
            self._in_run_on = False
        if len(answers) < 2:                           # couldn't really split it: read it the normal way
            self.pending = pending
            return None
        texts = [a.text if a.intent == "help" else OFFER_TAIL.sub("", a.text).strip() or a.text     # (help IS the "ask me...")
                 for a in answers[:-1]] + [answers[-1].text]
        return Reply(" ".join(texts), " + ".join(a.intent for a in answers), min(a.confidence for a in answers), "multi-question",
                     end_conversation=any(a.end_conversation for a in answers))

    def is_slang(self, text):
        """A whole message that's slang, not somebody's name ("bruh", "wsg")."""
        keys = slang_keys(text)
        return any(k in SLANG_MEANS or k in SLANG_YES or k in SLANG_LAUGH_OR_SAD or any(k in g for g in SLANG_LINES.values()) for k in keys)

    def _slang_sentence(self, text):
        """Slang inside a sentence: "im cooked", "school is ass", "imma go eat"."""
        said = lambda key, intent, **extra: Reply(self.say_line(key, **extra), intent, 1.0, "understanding")
        if SLANG_LAUGHING.match(text):
            return self._run_intent("laugh", "haha", 1.0)
        if SLANG_SLEEP.match(self.said_raw):
            return self._run_intent("good_night", "good night", 1.0)
        if SLANG_EAT.search(self.said_raw):
            return said("slang_eat", "food")
        if SLANG_COOKED.search(text):
            self.context.mentions["mood_bad"] = True
            return said("slang_cooked", "mood_bad")
        if SLANG_FEEL.search(text):
            return self._run_intent("mood_bad", text, 1.0)
        thing = SLANG_THING.match(text)
        if thing:
            subject, word = thing.group(1).strip().lower(), thing.group(2).lower()
            good = word in ("fire", "goated")
            about_her = re.search(r"\b(?:joke|jokes|you|your|ur|answer|answers|voice|face|story|stories|riddle|riddles)\b", subject)
            if subject in ("that", "this", "it", "that one") and (self.context.turns and self.context.turns[-1][1] in ("joke", "story", "riddle")):
                if not good:
                    return None                  # her joke flopped: she has her own lines for that
                about_her = True
            if about_her:
                return said("slang_love", "compliment") if good else said("slang_mid", "insult")
            if subject in ("that", "this", "it", "that one"):
                return said("slang_shock" if good else "slang_oof", "acknowledge")
            return said("slang_good_thing" if good else "slang_bad_thing", "acknowledge", thing=subject)
        return None

    def _slang(self, pending):
        """The whole message is slang: what it really means (see conversation_rules.py)."""
        raw = self.said_raw
        keys = slang_keys(raw)
        turns = self.context.turns
        recent = turns[-1][1] if turns else None
        said = lambda key, intent: Reply(self.say_line(key), intent, 1.0, "understanding")
        if any(k in SLANG_LAUGH_OR_SAD for k in keys):       # "crying" after a joke is a laugh. Otherwise, check on them
            if recent in ("joke", "laugh", "riddle", "teasing"):
                return self._run_intent("laugh", "haha", 1.0)
            return said("soft_check", "mood_bad")
        plain = next((SLANG_MEANS[k] for k in keys if k in SLANG_MEANS), None)
        if plain in ("haha", "lol"):
            return self._run_intent("laugh", "haha", 1.0)
        if plain:
            self.pending = pending
            return self._decide(plain)
        if any(k in SLANG_YES for k in keys):
            if pending:
                self.pending = pending
                return self._decide("yes")
            return said("slang_ok", "acknowledge")
        for line, words in SLANG_LINES.items():
            if any(k in words for k in keys):
                if self._sad_moment() and line in ("slang_shock", "slang_win", "slang_roast", "slang_love", "slang_mid", "slang_sus"):
                    return None                      # a hard moment: no jokey comeback
                intent = "insult" if line == "slang_mid" else "compliment" if line == "slang_love" else "acknowledge"
                return said(line, intent)
        return None

    def _flow_moves(self, text, pending):
        """Keeping the conversation together (every rule here comes from a break-test chat):
        what she was told, what was said before, changing the subject, odd messages."""
        if pending and pending.get("type") in ("riddle", "quiz", "teach", "forget_me"):
            return None
        typed, mentions, profile = self.typed or text, self.context.mentions, Profile(self.user) if self.user else None
        said = lambda key, intent, **extra: Reply(self.say_line(key, **extra), intent, 1.0, "understanding")
        if HYPERBOLE_DEAD.match(self.said_raw) and self._sad_moment():     # never a laugh on a hard day
            return said("soft_check", "mood_bad")
        if PROFANE.search(typed) and RUDE_FACT.search(typed):      # never saved, never said back
            return said("clean_rude_fact", "teasing")
        capital = self._capital(text)
        if capital:
            return capital
        if SALAM_LONG.match(self.said_raw):
            return said("salam_back", "greeting")
        if FACE_REQUEST.search(text) and not re.search(r"\b(?:don'?t|do not|never|stop|delete|forget)\b", text, re.IGNORECASE):
            return said("face_request_ok" if self.can_see else "face_request_no_camera", "face_request")
        if WHAT_SHE_SEES.search(text):
            sees = self.can_see and self.sees_face()
            return said("i_see_you" if sees else "i_see_nobody" if self.can_see else "face_request_no_camera", "senses")
        if OPINION_PLACE.search(text):
            return said("iraq_love", "feelings_robot", place=OPINION_PLACE.search(text).group(1).title())
        if WELCOME_HER.match(text):
            return said("welcome_thanks", "thanks")
        if WHAT_DID_YOU.match(text):
            return self._run_intent("help", "what can you do", 1.0)
        if CREATOR_NAME_ASK.search(text):
            return said("creator_name_ask", "creator")
        if CREATOR_INSULT.search(text):
            return said("creator_defend", "teasing")
        about = YOU_KNOW_ABOUT.match(typed) or ABOUT_IN_PLACE.match(typed) or YOU_KNOW_ABOUT.match(text) or ABOUT_IN_PLACE.match(text)   # (as typed: before the spell-fixer)
        if about and not re.match(r"^(?:me|him|her|it|that|this|them|what|anything)\b", about.group(1), re.IGNORECASE):
            subject = CITY_SPELLING.get(about.group(1).strip().lower(), about.group(1))     # Whisper: "Kerbera"
            found = self._look_up(f"tell me about {subject}", "trivia", 1.0, False)
            if found and found.source not in ("fallback", "asking"):
                return found
        inside = MY_NAME_INSIDE.search(text)                  # "hello everyone, welcome to our channel. my name is amir"
        if inside and len(text.split()) > 4 and self.user and inside.group(1).lower() != self.user["name"].lower() \
                and self.extract_name(f"my name is {inside.group(1)}"):
            return self._run_intent("name", f"my name is {inside.group(1)}", 1.0)
        piece = mentions.pop("fragment", None)         # "who" ... "made you": one thought, two messages
        if piece and piece[1] == self.turn - 1 and len(text.split()) <= 4 and not NEW_REQUEST.match(text):
            self.pending = pending
            return self._decide(f"{piece[0]} {text}")
        if FRAGMENT.match(text):
            mentions["fragment"] = (text.strip(" ?.!"), self.turn)
        # After a scary message
        if self._after_crisis():
            if NOT_SERIOUS.search(text):
                return said("after_crisis_ok", "mood_bad")
            if re.match(r"^\W*(?:ok(?:ay)? )?(?:thanks|thank you|thx|ty)\b", text, re.IGNORECASE):
                return said("after_crisis_thanks", "thanks")
        if POINTLESS.search(text):                # worrying, but not clearly a crisis: check on them
            mentions["life_heavy"] = self.turn
            return said("soft_check", "mood_bad")
        # Not really words
        if not re.search(r"[^\W\d_]", typed):
            turns_ = self.context.turns
            after_joke = bool(turns_) and turns_[-1][1] in ("joke", "laugh", "riddle", "teasing")
            if LAUGH_EMOJI.search(typed) or (after_joke and SAD_EMOJI.search(typed)):      # (😭 after a joke = crying laughing)
                return self._run_intent("laugh", "haha", 1.0)
            if SAD_EMOJI.search(typed):
                return self._run_intent("mood_bad", "im sad", 1.0)
            if HEART_EMOJI.search(typed):
                return said("heart_back", "friendship")
            if WAVE_EMOJI.search(typed):
                return self._run_intent("greeting", "hi", 1.0)
            if PRAY_EMOJI.search(typed):
                return self._run_intent("thanks", "thanks", 1.0)
            if FIRE_EMOJI.search(typed):
                return said("slang_love", "compliment")
            if ROBOT_EMOJI.search(typed):
                return said("robot_emoji", "who_are_you")
        printed = PRINT_CODE.search(typed)
        if printed:
            return said("ran_print", "how_i_work", output=printed.group(1))
        if CODE_LIKE.search(typed):
            return said("code_message", "how_i_work")
        move = self._slang(pending) if self.is_slang(self.said_raw) and text == self.slang_turn_text else None
        if move:
            return move
        move = self._slang_sentence(text)
        if move:
            return move
        if WYD_IN_MY.match(text):
            current = mentions.get("life_talk")
            if current and "life_" + current[0] + "_think" in self.lines:
                return Reply(self.say_line("life_" + current[0] + "_think"), "life_talk", 1.0, "understanding")
        if WHO_MADE_YOU.match(text):
            return self._run_intent("creator", "who made you", 1.0)
        if ROBOT_PRAISE.match(text):
            return self._run_intent("compliment", "you are awesome", 1.0)
        if HER_SKILLS.search(text):
            return self._run_intent("help", "what can you do", 1.0)
        for pattern, key in ((BOOK_SIZE, "book_size"), (BOOK_DATE, "book_date"), (BOOK_SOURCE, "book_source"),
                             (BOOK_GAPS, "book_gaps"), (CAN_BE_WRONG, "can_be_wrong")):
            if pattern.search(text):
                return said(key, "how_i_work")
        if HER_SIZE.search(text):
            return said("her_parameters", "how_i_work")
        if INSHALLAH.match(self.said_raw):
            return said("inshallah_line", "motivation")
        one = ASK_FOR_ONE.search(text)
        if one:
            tag = {"fact": "fun_fact", "fun fact": "fun_fact"}.get(one.group(1).lower(), one.group(1).lower())
            return self._run_intent(tag, f"tell me a {one.group(1)}", 1.0)
        if HEADS_OR_TAILS.match(text):
            return self._run_intent("coin_flip", "flip a coin", 1.0)
        if JUST_WHAT_DO.match(text):
            return self._run_intent("help", "what can you do", 1.0)
        equals = EQUALS_WHAT.match(text)
        if equals and skills.is_math_question(equals.group(1)):
            return self._run_intent("math", equals.group(1), 1.0)
        if HER_GENDER.search(text):
            self.pending = pending
            return self._decide("are you a boy or a girl")
        if HER_LANGUAGE.search(text):
            return said("her_language", "how_i_work")
        if HER_HOME.match(text):
            return said("her_home", "where_live")
        if GOTTA_GO.match(text):
            return self._run_intent("goodbye", "bye", 1.0)
        failing = FAILING.match(text)
        if failing:
            mentions["mood_bad"] = True
            return said("failing_class", "study", thing=failing.group(1).strip())
        if WHAT_ARE_YOU.match(text):
            return self._run_intent("who_are_you", "who are you", 1.0)
        if NO_FEELINGS.search(text):
            return self._quick("robots_feel", "feelings_robot")
        into = IM_INTO.match(text)
        if into:
            for thing in into.groups():
                profile._count("likes", thing.strip().lower())
            self.memory.save()
            return said("into_both", "hobby", one=into.group(1).strip(), two=into.group(2).strip())
        intro = NAME_INTRO.match(text)
        if intro and intro.group(1).lower() not in ("eidith", "edith") and self.classify(text)[0] == "name" and self.extract_name(text):
            return self._run_intent("name", text, 1.0)
        if WHAT_CAN_YOU.match(text):
            return self._run_intent("help", text, 1.0)
        if CAN_DO_MATH.match(text):
            return said("can_do_math", "math")
        if WHY_HER_NAME.search(text):
            return said("name_why", "who_are_you")
        word = typed.strip().lower()
        # a run of neighboring keys ("asdfg"), not any word typed on one row ("salad", "pretty", "hahaha")
        if re.fullmatch(r"[a-z]{5,}", word) and (any(word[i:i + 5] in row or word[i:i + 5] in row[::-1]
                                                     for row in KEY_ROWS for i in range(len(word) - 4))
                                                 or (len(word) >= 6 and not re.search(r"[aeiouy]", word))):
            return said("keyboard_smash", "acknowledge")
        # The same message again and again
        turns = self.context.turns
        last_intent = turns[-1][1] if turns else None
        if not pending and len(turns) >= 2 and all(t[0] == text for t in list(turns)[-2:]) and last_intent not in ALWAYS_LET_REPEAT:
            return said("same_again", "confused")
        # Changing the subject: the sad mood doesn't follow you there
        moved = CHANGE_SUBJECT.match(text)
        if moved or HAPPY_TOPIC.search(text):
            was_heavy = any(key in mentions for key in ("mood_bad", "conflict", "life_heavy", "hurt_event", "grief"))
            for key in ("mood_bad", "conflict", "life_heavy", "hurt_event", "life_talk", "grief"):
                mentions.pop(key, None)
            if moved and moved.group(1).strip():
                self.pending = pending
                return self._decide(moved.group(1))
            if not moved:
                return said("happy_topic", "change_topic")
            return said("gentle_change", "change_topic") if was_heavy else self._run_intent("change_topic", text, 1.0)
        # "that makes no sense" about her joke or riddle: she explains THAT one
        recent = turns[-1][1] if turns else None
        if recent == "joke" and JOKE_CONFUSED.search(text):
            why = self._joke_why(turns[-1][2])
            if why:
                return said("joke_why", "joke", why=why)
        if recent == "story" and JOKE_CONFUSED.search(text):
            why = self._joke_why(turns[-1][2], "stories")
            if why:
                return said("joke_why", "story", why=why)
        if recent == "riddle" and self.last_said.get("riddle") and (JOKE_CONFUSED.search(text) or RIDDLE_DOUBT.search(text)) \
                and (not NEW_REQUEST.match(text) or ABOUT_THE_ANSWER.search(text)) \
                and not (pending and pending.get("type") == "riddle"):
            why = self._riddle_why(text)
            if why:
                return said("riddle_why", "riddle", why=why)
        if WHATS_NEW.match(text):
            return said("whats_new", "how_are_you")
        if WHAT_LEARNED.match(text):
            return self._run_intent("what_did_you_learn", text, 1.0)
        if PLAY_GAME.match(text):
            return self._run_intent("play_game", text, 1.0)
        if SWORE_AT_ME.match(text):
            return said("swore_at_me", "insult")
        if JUST_KIDDING_NOW.match(text) and recent == "insult":
            return said("just_kidding_ok", "teasing")
        topic = WHAT_ABOUT_TOPIC.match(text)          # "what about math": the subject itself, not "New Math"
        if topic and topic.group(1).lower() == "video games":
            return said("video_games_topic", "knowledge")
        if topic and topic.group(1).lower() == "energy":     # (the "Energy" article is only a list of meanings)
            return said("energy_topic", "knowledge")
        if topic and topic.group(1).lower() in EVERYDAY_TOPICS:
            subject = topic.group(1).lower().replace("video games", "video game")
            found = self._look_up(f"tell me about {subject}", "trivia", 1.0, False)
            if found and found.source == "encyclopedia":
                return found
        part = LIKED_PART.match(text)                 # "idk the story" (of the movie) is not "tell me a story"
        if part:
            return said("liked_part", "movies_tv", part=part.group(1).lower())
        movie = LIKED_MOVIE.match(text)
        if movie:
            return said("liked_movie", "movies_tv", movie=movie.group(1).title())
        if not profile:
            return None
        if config.EVENT_MODE and HOW_YOU_LEARN.search(text):     # the true answer for today
            return said("event_how_learn", "how_i_work")
        # What she was told
        if OTHER_VISITORS.search(text):               # never what somebody else said
            return said("other_visitors", "privacy")
        parent = PARENT_WORD.search(text)
        if parent:
            mentions["last_parent"] = parent.group(1).lower()
        joke = NAME_JOKE.search(text)
        if joke:
            return self._run_intent("name", f"my name is {joke.group(1)}", 1.0)
        if REMEMBER_ME.match(text):
            known = [k for k in profile.summary_parts() if not k.startswith("we talk")]
            key = "remember_you_facts" if known else "remember_you_new"
            return said(key, "about_me", name=self.user["name"], facts=join_list(known[:3]) if known else "")
        asked = PERSON_ASK.search(text)
        if asked:
            who = asked.group(1).lower()
            name = profile.data["people"].get(who)
            return said("person_known" if name else "person_unknown", "about_me", who=who, person=name or "")
        gone = FORGET_PERSON.match(text)
        if gone:
            who = gone.group(1).lower()
            had = profile.data["people"].pop(who, None)
            self.memory.save()
            return said("person_forgotten" if had else "person_unknown", "about_me", who=who, person=had or "")
        named = NAMED.search(typed)
        if named and not looks_like_question(text) and named.group(2).lower() not in ("a", "the", "not"):
            who, name = named.group(1).lower(), named.group(2).capitalize()
            profile.data["people"][who] = name
            self.memory.save()
            line = said("pet_named" if who in ("cat", "dog") else "person_named", "about_me", who=who, person=name)
            also = AND_I_LOVE.search(text)            # "...and i love painting": she heard that too
            if also:
                line.text += " " + self.say_line("and_you_like", thing=also.group(1).strip())
            return line
        if LIKES_ASK.match(text):
            likes = profile.top("likes", 5)
            return said("your_likes", "about_me", likes=join_list(likes)) if likes else said("your_likes_none", "about_me")
        changed = CHANGED_MIND.match(text)
        if changed:
            thing = changed.group(1).strip().lower()
            profile.data["likes"].pop(thing, None)
            if self.user["facts"].get("hobby", "").lower() == thing:
                self.user["facts"].pop("hobby")
            self.memory.save()
            return said("changed_mind", "about_me", thing=thing)
        favorite = FAVORITE_ASK.search(text)
        if favorite:
            thing = favorite.group(1).lower()
            value = self.user["facts"].get("favorite " + thing)
            return said("your_favorite" if value else "your_favorite_none", "about_me", thing=thing, value=value or "")
        if STUDY_ASK.match(text):
            study = profile.data["about"].get("study")
            return said("your_study" if study else "your_study_none", "about_me", study=study or "")
        about = SAID_ABOUT.search(text)
        if about:
            stem = about.group(1).lower().rstrip("s")
            found = next((t[0] for t in reversed(list(turns)) if stem in t[0].lower()), None)
            return said("said_about" if found else "said_about_none", "conversation_recap", said=clean(found or "", 90),
                        subject=about.group(1).lower())
        before = BEFORE_TOPIC.search(text)
        if before:
            stem = before.group(1).lower().rstrip("s")
            history = list(turns)
            where = next((i for i, t in enumerate(history) if stem in t[0].lower()), None)
            earlier = [t[0] for t in history[:where or 0] if t[1] not in ("repeat", "conversation_recap")]   # not "say that again"
            if earlier:
                return said("before_topic", "conversation_recap", said=clean(earlier[-1], 90), subject=before.group(1).lower())
        # Parents and big decisions
        wants = PARENT_WANTS.search(text)
        if wants and (parent or mentions.get("last_parent")):
            who = (parent.group(1) if parent else mentions["last_parent"]).lower()
            mentions["parent_wants"] = (who, wants.group(1).lower())
            mentions["life_talk"], mentions["life_heavy"] = ("parents_choice", self.turn), self.turn
            return said("parent_wants", "life_talk", who=who, job=wants.group(1).lower())
        if PARENT_WANTS_ASK.search(text) and mentions.get("parent_wants"):
            who, job = mentions["parent_wants"]
            return said("parent_wants_recall", "about_me", who=who, job=job)
        who = mentions.get("last_parent")
        current = mentions.get("life_talk")
        if current and current[0] == "parents_choice" and self.turn - current[1] <= 8 and THINK_ASK.match(text):
            mentions["life_talk"] = (current[0], self.turn)
            return Reply(self.say_line("life_parents_choice_think"), "life_talk", 1.0, "understanding")
        if THEY_SAID_WASTING.search(text):
            mentions["life_heavy"] = self.turn
            return said("they_said_wasting", "life_talk", who=who or "they")
        if BACK_TO_PARENT.search(text):
            mentions["life_heavy"] = self.turn
            wanted = mentions.get("parent_wants")
            return said("back_to_parent_job" if wanted else "back_to_parent", "life_talk", who=who or "them",
                        job=wanted[1] if wanted else "")
        if WASTING_LIFE.search(text):
            mentions["life_heavy"] = self.turn
            return said("not_wasting", "life_talk")
        if TELL_PARENT.search(text):
            mentions["life_heavy"] = self.turn
            return said("tell_parent", "life_talk", who=parent.group(1).lower() if parent else who or "them")
        if who:
            if SAY_IT_HOW.match(text):
                return said("say_it_how", "life_talk", who=who)
            if PARENT_ANGRY.match(text):
                return said("parent_forgive" if "forgive" in text.lower() else "parent_angry", "life_talk", who=who)
            if PARENT_WILL_TRY.match(text) or PARENT_WILL_TRY.match(typed):   # (as typed: the spell-fixer dislikes "aight")
                return said("parent_will_try", "life_talk", who=who)
        # About her and the chat itself
        if HOW_UNDERSTAND.search(text):
            return self._quick("how_understand", "how_i_work")
        if NOT_UNDERSTOOD.search(text):
            return self._quick("when_lost", "how_i_work")
        if WATCH_MOVIES.search(text):
            mentions["admitted"] = self.turn
            return said("cant_watch", "robot_favorites")
        if YOU_LIED.match(text):
            return said("i_lied", "my_fault")
        if SOUND_ROBOT.search(text):
            return said("sound_robot", "teasing")
        if YOU_FIRST.match(text):
            return said("you_first", "what_about_you")
        if self.last_quick and self.turn - self.last_quick[1] <= 2 and self.last_quick[0] + "_you" in self.lines \
                and re.match(r"^\W*(?:ok(?:ay)? |but |so |and )*what do (?:you|u) think\W*$", text, re.IGNORECASE):
            return said(self.last_quick[0] + "_you", "feelings_robot")
        if THATS_DEEP_NOW.match(text):
            return said("thats_deep_thanks", "acknowledge")
        if CAN_HEAR_ME.match(text):
            return self._run_intent("senses", "can you hear me", 1.0)
        if NOT_ANSWERING.search(text):
            return said("im_here", "my_fault")
        if SAME_THING.search(text):
            return said("say_it_then", "acknowledge")
        if FIRST_NUMBER.search(text) and mentions.get("math_start"):
            return said("math_first", "math", expression=mentions["math_start"])
        if TEACHER_HERE.search(text) and not re.search(r"\bmy (?:teacher|professor|doctor)\b", text, re.IGNORECASE):
            if re.search(r"\bteach|professor|lecturer|instructor\b", text, re.IGNORECASE):
                profile.data["about"]["job"] = "teacher"
                self.memory.save()
            again = mentions.get("teacher_hello")
            mentions["teacher_hello"] = True
            return said("teacher_again" if again else "teacher_hello", "greeting", name=self.user["name"])
        if re.match(r"^\W*(?:what(?:'?s| is) )?(?:the )?(?:sqrt|square root)(?: of)?\s*\d", text, re.IGNORECASE):
            return self._run_intent("math", text, 1.0)
        if SOMETHING_INTERESTING.search(text):
            return self._run_intent("fun_fact", text, 1.0)
        if JUST_WHATS_UP.match(text) and last_intent == "greeting":
            return self._run_intent("how_are_you", "how are you", 1.0)
        return self._who_did(text)

    def _who_did(self, text):
        """'who invented the telephone': a sentence that says WHO (it used to describe telephones)."""
        match = WHO_DID.match(text)
        books = self.encyclopedia
        if not match or not (books and books.ready):
            return None
        answer, score, teacher, _ = self._search_trivia(text)
        if score >= config.KNOWLEDGE_STRONG_MATCH:
            return self._trivia_reply(answer, score, teacher)
        verb, thing = match.group(1).lower(), match.group(2)
        found = books.about(thing, hint="movie film" if verb == "directed" else "")
        if not isinstance(found, Article):
            return None
        sentence = books.who_did(found, verb)
        self.context.subject = found
        if sentence:
            return self._fact_reply(sentence, 2.0, found)
        return Reply(self.say_line("wiki_who_unknown", title=self._option_name(found.title), verb=verb),
                     "encyclopedia", 1.0, "encyclopedia")

    # ---------- Staying on a subject (a long chat about one thing) ----------

    @staticmethod
    def _is_about(article, he):
        """Is this article about a man (he=True) or a woman? Counted from its own sentences."""
        text = " ".join(article.sentences[:25])
        men, women = len(re.findall(r"\b(?:He|he|his|him)\b", text)), len(re.findall(r"\b(?:She|she|her)\b", text))
        mine, other = (men, women) if he else (women, men)
        return mine >= 2 and mine > 2 * other

    def _about_subject(self, text):
        """The next question about what you're ALREADY talking about, even when it only makes
        sense with the earlier messages: "where?", "did she have kids?", "which one is bigger?".
        Returns None if it isn't one (people in your own life were already found by threads.py)."""
        books, subject = self.encyclopedia, self.context.subject
        if not (books and books.ready):
            return None
        match = COMPARE.match(text)
        if match:
            return self._compare(match.group(1).lower(), match.group(2))
        if not isinstance(subject, Article) or self.context.subject_age > 2 or ABOUT_ME.search(text):
            return None
        not_found = lambda: Reply(self.say_line("wiki_not_found", title=self._option_name(subject.title)),
                                  "encyclopedia", 1.0, "encyclopedia")
        bare = BARE_WH.match(text)
        if bare:
            last = self.context.last_question
            if not last or self.context.subject_age or self.context.topic != "encyclopedia" \
                    or not WH_QUESTION.match(last):
                return None
            question = re.sub(r"^\W*[a-z']+", bare.group(1).lower(), last.strip(), count=1, flags=re.IGNORECASE)
        else:
            who = HE_OR_SHE.search(text)
            if not who or not self._is_about(subject, he=bool(who.group(1))):
                return None
            if THINK_OF.search(text):
                return Reply(self.say_line("wiki_opinion", title=self._option_name(subject.title)),
                             "encyclopedia", 1.0, "encyclopedia")
            if not looks_like_question(text) or TALKS_TO_HER.search(text):
                return None
            question = text
        sentence, score = books.answer(subject, question)
        if score < config.ENCYCLOPEDIA_ANSWER_MIN:
            return not_found()
        self.context.last_question = self._without_subject(question, subject)
        return self._fact_reply(sentence, score, subject)

    def _age_at_death(self, text):
        """'how old was einstein when he died' is about history, not your grief
        ("how old was my grandpa when he died" still is)."""
        match = AGE_DIED.match(text)
        if not match or ABOUT_ME.search(text) or not (self.encyclopedia and self.encyclopedia.ready):
            return None
        name = match.group(1).strip()
        if re.match(r"^(?:he|she|they)$", name, re.IGNORECASE):
            found = self.context.subject if self.context.topic == "encyclopedia" else None
        else:
            found = None if self.memory.knows(name) or PERSONAL.search(name) else self.encyclopedia.about(name)
        if not isinstance(found, Article):
            return None
        age = next((a for a in map(age_at_death, self.encyclopedia.same_article(found)) if a), None)
        self.context.subject = found
        if age:
            return Reply(self.say_line("wiki_age_died", title=self._option_name(found.title), age=age),
                         "encyclopedia", 1.0, "encyclopedia")
        return Reply(self.say_line("wiki_not_found", title=self._option_name(found.title)),
                     "encyclopedia", 1.0, "encyclopedia")

    def _compare(self, word, names):
        """'which one is bigger?' / 'what's bigger, the sun or the moon?'. She doesn't do the
        comparing: she reads the fact about each one, and only if both have a number."""
        pair = re.match(r"(.+?)\s+or\s+(.+)$", names, re.IGNORECASE)
        if pair:
            articles = [self.encyclopedia.about(pair.group(i)) for i in (1, 2)]
        elif not names and self.context.subject is not None:
            articles = [self.context.other_subject, self.context.subject]
        else:
            return None
        if not all(isinstance(a, Article) for a in articles):
            return None
        facts = []
        for article in articles:
            facts.append(next((s for a in self.encyclopedia.same_article(article)
                               if (s := measured(a, COMPARE_ASKS[word]))), None))
        self.context.subject = articles[1]
        first, second = (self._option_name(a.title) for a in articles)
        if None in facts:
            return Reply(self.say_line("wiki_compare_unknown", first=first, second=second),
                         "encyclopedia", 1.0, "encyclopedia")
        return Reply(self.say_line("wiki_compare", first=first, second=second, fact1=facts[0], fact2=facts[1]),
                     "encyclopedia", 1.0, "encyclopedia")

    def _riddle_why(self, text):
        """Why that riddle's answer works: the riddle they name ("a needle doesnt have an eye"),
        or else the last one she asked."""
        riddles = self.intents["riddle"]["riddles"]
        named = next((r for r in riddles if any(re.search(rf"\b{a}", text, re.IGNORECASE) for a in r["answers"] if len(a) > 3)), None)
        return (named or self.last_said.get("riddle") or {}).get("why")

    def _joke_why(self, said, kind="jokes"):
        """Why her last joke is funny, or what her story meant (data/joke_explanations.json), or None."""
        if not hasattr(self, "_joke_notes"):
            try:
                self._joke_notes = json.load(open(config.DATA_DIR / "joke_explanations.json", encoding="utf-8"))
            except (OSError, ValueError):
                self._joke_notes = {}
        return next((why for clue, why in self._joke_notes.get(kind, {}).items() if clue in said), None)

    def _quick_moves(self, text, pending):
        """Messages about the conversation itself, checked before her pending question
        (each one comes from a real chat where she got it wrong):
        - "no you sound awful" after a joke: a roast of the joke, not a new insult
        - "what does this have to do with algebra": she went off track, admit it
        - "i didn't tell you to": she jumped ahead, admit it
        - "im going to say one" during would-you-rather: your turn to ask
        - "would you rather eat pizza or burgers": YOUR question, she answers it
        - "did you know black holes can swallow galaxies?": you're sharing a fact
        - "what else" right after an article: more about it"""
        last_intent = self.context.turns[-1][1] if self.context.turns else None
        short = len(text.split()) <= 7
        if BYE_AT_END.search(text) and not looks_like_question(text):     # "thank you eidith goodbye"
            return self._run_intent("goodbye", text, 1.0)
        more_math = MATH_MORE.match(text)
        if more_math and last_intent == "math" and "math_result" in self.context.mentions:
            previous = self.context.mentions["math_result"]
            number = f"{previous:g}" if isinstance(previous, float) else str(previous)
            operator = MATH_WORDS_MORE.get(more_math.group(1).lower(), more_math.group(1))     # "now divide by 5"
            return self._run_intent("math", f"what is {number} {operator} {more_math.group(2)}", 1.0)
        choice = USER_CHOICE.match(text)            # "pizza or shawarma": she picks one
        if choice and not pending and not {choice.group(1).lower(), choice.group(2).lower()} & {"yes", "no", "not", "nah"}:
            options = [choice.group(1), choice.group(2)]
            bad = [bool(NO_THANKS.search(o)) for o in options]
            pick = options[bad.index(False)] if any(bad) and not all(bad) else random.choice(options)
            other = options[1] if pick == options[0] else options[0]
            self.pending = {"type": "their_choice", "pick": pick, "other": other}
            return Reply(self.say_line("pick_one", pick=pick, other=other), "would_you_rather", 1.0, "game")
        if pending and pending["type"] == "their_choice":
            said = text.lower()
            if pending["pick"].lower() in said:
                return Reply(self.say_line("same_pick", pick=pending["pick"]), "laugh", 1.0, "game")
            if pending["other"].lower() in said:
                return Reply(self.say_line("other_pick", pick=pending["other"]), "acknowledge", 1.0, "game")
        if last_intent in ("joke", "laugh") and short and JOKE_BAD.search(text):
            return Reply(self.say_line("joke_flopped"), "teasing", 1.0, "understanding")
        off = OFF_TRACK.search(text)
        if off:
            subject = (off.group(1) or "").strip(" ?.!")
            line = self.say_line("off_track_subject", subject=subject) if subject else self.say_line("off_track")
            return Reply(line, "my_fault", 1.0, "understanding")
        sad_recently = self.context.mentions.get("mood_bad") or self.context.mentions.get("bad_event") or any(
            "mood_bad" in intent or intent in ("bad_news", "grief") or self.composer.feeling(said) == "negative"
            for said, intent, _ in self.context.turns[-3:])          # ("today was terrible, my boss yelled at me")
        if ADVICE.search(text) and sad_recently and not (CRUSH_TALK.search(text) or FRIEND_DISTANT.search(text)) \
                and not re.search(r"\bif (?:you|u) (?:could|were|had)\b", text, re.IGNORECASE) \
                and not any(pattern.search(text) for _, pattern in LIFE_TALK):        # (loneliness etc.: their own advice)
            return Reply(self.say_line("bad_day_advice"), "motivation", 1.0, "understanding")   # (a crush / a friend: their own advice)
        if NOT_ASKED.match(text):
            return Reply(self.say_line("not_asked"), "my_fault", 1.0, "understanding")
        if last_intent in ("would_you_rather", "quiz", "riddle") and MY_TURN.match(text):
            self.pending = {"type": "their_question", "game": last_intent}
            return Reply(self.say_line("your_turn"), last_intent, 1.0, "game")
        wyr = USER_WYR.search(text)            # an ANSWER never starts with "would you rather": it's yours
        if wyr:
            return Reply(self._answer_their_wyr(wyr.group(1), wyr.group(2)), "would_you_rather", 1.0, "game")
        fact = DID_YOU_KNOW.match(text)
        if fact and not WH_QUESTION.match(fact.group(1)) and len(fact.group(1).split()) >= 4 and not GOOD_WORDS.search(text):
            return Reply(self.say_line("did_you_know"), "fun_fact", 1.0, "understanding")
        if WHAT_ELSE.match(text) and self.context.subject is not None and self.context.topic in ("encyclopedia", "knowledge"):
            return self._run_intent("tell_more", text, 1.0)
        recent = [t[1] for t in self.context.turns[-2:]]
        if ANOTHER.match(text):                     # "another one" after a joke: another joke
            game = next((i for i in reversed(recent) if i in REPEATABLE), None)
            if game:
                self.pending = None
                return self._run_intent(game, game, 1.0)
        if last_intent == "joke" and JOKE_GOOD.search(text):
            return Reply(self.say_line("joke_landed"), "laugh", 1.0, "understanding")
        if SMARTER.search(text):
            return self._quick("smarter_than_you", "compare_ai")
        if CAN_I_ASK.match(text):
            return Reply(self.say_line("ask_away"), "acknowledge", 1.0, "understanding")
        if CRUSH.search(text):
            return Reply(self.say_line("crush"), "feelings_robot", 1.0, "understanding")
        if THATS_DEEP.match(text):
            return Reply(self.say_line("thats_deep"), "acknowledge", 1.0, "understanding")
        if HUMANS_GOOD.search(text):
            self.discussions.reset()                 # a new question, not the old robot-jobs discussion
            return self._quick("humans_good", "discussion")
        # "why?" right after one of these answers: her reason (the line "<key>_why" in intents.json)
        if WHY_ONLY.match(text) and self.last_quick and self.last_quick[1] == self.turn - 1 \
                and self.last_quick[0] + "_why" in self.lines:
            return Reply(self.say_line(self.last_quick[0] + "_why"), "why_question", 1.0, "understanding")
        age = TURNING_AGE.search(text)               # "im turning 20": react to the age
        if age:
            years = int(age.group(1) or age.group(2))
            key = "turning_age_big" if years % 10 == 0 or years == 18 else "turning_age"
            return Reply(self.say_line(key, age=years), "good_news", 1.0, "understanding")
        if GIFT.search(text):                         # "what should i get my mom": ask what they like
            self.last_quick = ("gift_ask", self.turn)
            return Reply(self.say_line("gift_ask"), "advice", 1.0, "understanding")
        if self.last_quick and self.last_quick[0] == "gift_ask" and self.last_quick[1] == self.turn - 1:
            ideas = [idea for pattern, idea in GIFT_IDEAS.items() if re.search(pattern, text, re.IGNORECASE)]
            if ideas:                                 # "she likes flowers and cooking" -> real ideas
                said = ideas[0][0].upper() + ideas[0][1:] + "." + (f" Or {ideas[1]}." if len(ideas) > 1 else "")
                return Reply(self.say_line("gift_ideas", ideas=said), "advice", 1.0, "understanding")
        if GOOD_IDEA.match(text) and ("advice" in recent or "motivation" in recent):      # "good idea" after her gift ideas / tips
            return Reply(self.say_line("glad_helped"), "acknowledge", 1.0, "understanding")
        mine = MINE_IS.match(text)
        if mine and last_intent == "robot_favorites" and not NO_THANKS.search(text):
            thing = mine.group(1).strip()
            return Reply(self.say_line("their_favorite", thing=thing, Thing=thing[0].upper() + thing[1:]),
                         "favorite", 1.0, "understanding")
        if "robot_favorites" in recent and WHY_START.match(text) and len(text.split()) <= 4:   # "why blue": HER reason
            return Reply(self.say_line("favorite_why"), "robot_favorites", 1.0, "understanding")
        if last_intent == "creator" and ABOUT_CREATOR.search(text) and len(text.split()) <= 8 and not CREATOR_NAME.search(text):
            return Reply(self.say_line("creator_more"), "creator", 1.0, "understanding")    # "is he smart"
        if PYTHON_HELP.search(text):
            self.context.mentions["python_help"] = self.turn
            return Reply(self.say_line("python_help"), "coding_ai", 1.0, "understanding")
        # "and a dictionary" right after a Python answer: the Python dictionary, not the book
        follow = WHAT_ABOUT.match(text)
        if follow and self.context.turns and self.context.turns[-1][1] == "knowledge" \
                and re.search(r"\bpython\b|\bcode\b|\blist\b|\bloop\b|\bprint\b|\binput\b|\bvariable\b|\bfunction\b|\bstring\b",
                              self.context.turns[-1][0] + " " + (self.context.turns[-1][2] or ""), re.IGNORECASE):
            answer, score, _, new_words = self.knowledge.search(f"what is {follow.group(1)} in python")
            if score >= config.KNOWLEDGE_STRONG_MATCH and not new_words:
                return Reply(answer, "knowledge", score, "knowledge")
        if SEE_ME.search(text):                      # "do you see me?": the camera's true answer
            return Reply(self._handle_senses(text, "senses"), "senses", 1.0, "understanding")
        # "Pretty cool, right?" -> "yeah thats pretty cool": you AGREE (not news to react to)
        her_last = self.context.turns[-1][2] if self.context.turns else ""
        if her_last and TAG_QUESTION.search(her_last) and len(text.split()) <= 8 and not looks_like_question(text):
            if AGREE.match(text) and not DISAGREE.match(text):
                return Reply(self.say_line("agree_back"), "yes", 1.0, "understanding")
            if DISAGREE.match(text) and len(text.split()) <= 4 and not MOVING_ON.search(text):
                return Reply(self.say_line("disagree_back"), "no", 1.0, "understanding")
        facts_before = last_intent in ("fun_fact", "knowledge", "encyclopedia", "trivia")
        # (a bare "cool" in a slow chat is left to the bridge: she brings up a new topic)
        if COMMENT.match(text) and her_last and (not pending or pending.get("type") == "follow_up") \
                and (len(text.split()) > 1 or facts_before):
            if last_intent in ("fun_fact", "knowledge", "encyclopedia", "trivia"):
                follow = self.intents["fun_fact"].get("follow_up")
                if last_intent == "fun_fact" and follow:
                    self.pending = {"type": "follow_up", **follow}   # "yes" next = another fact
                return Reply(self.say_line("fact_wow" if last_intent == "fun_fact" else "fact_wow_plain"),
                             "acknowledge", 1.0, "understanding")
            return Reply(self.say_line("agree_back"), "acknowledge", 1.0, "understanding")
        if KNEW_ALREADY.search(text) and any(i in ("fun_fact", "knowledge", "encyclopedia", "math") for i in recent):
            return Reply(self.say_line("knew_already"), "how_i_work", 1.0, "understanding")
        if CANT_EAT.search(text):
            return Reply(self.say_line("cant_eat"), "food", 1.0, "understanding")
        taste = HER_TASTE_QUESTION.search(her_last or "")
        if MIRROR.match(text) and taste:              # "What kind of music do you like?" -> "what kind" -> hers
            return self._decide(f"what is your favorite {taste.group(1) or taste.group(2)}")
        if PRONOUN_FAVORITE.match(text):
            return Reply(self.say_line("pronoun_favorite"), "favorite", 1.0, "understanding")
        # "Want a fun fact?" -> "idk you pick": that's a yes
        if pending and pending.get("type") == "follow_up" and YOU_PICK.match(text):
            self.pending = pending
            return self._decide("yes")
        her_asked = self.her_question[2] if self.her_question and self.her_question[1] == self.turn - 1 else None
        if MIRROR_TAIL.search(text) and her_asked:     # she asked "what are you up to?" -> "nothing much hbu"
            answer = self._decide(her_asked)
            if answer and answer.source not in ("fallback", "asking"):
                return answer
        if HER_NOT_ENOUGH.search(text):
            return self._quick("her_not_enough", "feelings_robot")
        if MEMORY_DELETED.search(text):
            return self._quick("memory_deleted", "how_i_work")
        if COMPLIMENT_HER.search(text) and not looks_like_question(text):
            return self._run_intent("compliment", text, 1.0)    # "you're kind of wise for a robot": a compliment, always
        if TELL_PERSONAL.search(text) and len(text.split()) <= 10:
            key = "deep_question_ok" if re.search(r"\bquestion|\bask\b", text, re.IGNORECASE) else "tell_me_anything"
            return Reply(self.say_line(key), "acknowledge", 1.0, "understanding")
        life = self._life_talk(text)
        if life:
            return life
        if CRUSH_TALK.search(text) and ADVICE_ASK.search(text):     # a crush question gets crush advice, always
            return Reply(self.say_line("crush_advice"), "advice", 1.0, "understanding")
        if CONFLICT.search(text):                    # "i had a fight with my best friend": remember it
            self.context.mentions["conflict"] = self.turn
        if self.context.mentions.get("conflict") is not None and self.turn - self.context.mentions["conflict"] <= 10 \
                and self.turn != self.context.mentions["conflict"]:
            for key, pattern in CONFLICT_MOVES:
                if pattern.search(text):
                    return Reply(self.say_line(key), "advice", 1.0, "understanding")
        if FEEL_BETTER.search(text) and (self._sad_moment() or self.context.mentions.get("conflict") is not None):
            self.context.mentions.pop("mood_bad", None)
            key = "feel_better_conflict" if self.context.mentions.pop("conflict", None) is not None else "feel_better"
            return Reply(self.say_line(key), "mood_good", 1.0, "understanding")
        if last_intent == "friendship" and re.match(r"^\W*(?:who|like who|who are they|who else)\W*\??$", text, re.IGNORECASE):
            return Reply(self.say_line("her_friends"), "friendship", 1.0, "understanding")
        if GOTTA_SLEEP.search(text) and not looks_like_question(text):     # "ok i gotta sleep": good night
            return self._run_intent("good_night", text, 1.0)
        if CAN_WE_TALK.match(text):
            return Reply(self.say_line("can_we_talk"), "acknowledge", 1.0, "understanding")
        for key, pattern in DEEP_QUESTIONS:
            if pattern.search(text):
                if WHY_START.match(text) and self.last_quick and self.last_quick[0] == key and key + "_why" in self.lines:
                    return Reply(self.say_line(key + "_why"), "why_question", 1.0, "understanding")   # "why do people...?"
                return self._quick(key, "feelings_robot")
        if not re.sub(r"[\W_]+", "", text):           # "?" / "..." alone
            return Reply(self.say_line("only_punctuation"), "acknowledge", 1.0, "understanding")
        if FORGET_FACE.search(text):                   # main.py deletes the photos (reply intent "forget_face")
            return Reply(self.say_line("face_forgotten" if self.can_see else "face_none"), "forget_face", 1.0, "understanding")
        if PRIVACY.search(text):
            return self._quick("privacy", "how_i_work")
        if MANY_FACES.search(text):
            return Reply(self.say_line("many_faces"), "senses", 1.0, "understanding")
        if FACE_HOW.search(text):
            return self._quick("face_how", "how_i_work")
        if self.last_quick and self.last_quick[0] in ("face_how", "face_accuracy", "face_lookalike") \
                and self.turn - self.last_quick[1] <= 3:
            for key, pattern in FACE_FOLLOW:
                if pattern.search(text):
                    return self._quick(key, "how_i_work")
        if last_intent == "story" and STORY_SHORT.search(text):
            return Reply(self.say_line("story_short"), "story", 1.0, "understanding")
        if self._after_crisis() and DISMISS.match(text) and len(text.split()) <= 6                 and self.context.mentions.get("after_crisis_said", 0) < 2:       # (twice at most, then normal chat)
            self.context.mentions["after_crisis_said"] = self.context.mentions.get("after_crisis_said", 0) + 1
            return Reply(self.say_line("after_crisis"), "crisis", 1.0, "safety")   # "im fine forget it": still gentle
        if HURT_OTHERS.search(text):
            return Reply(self.say_line("hurt_others"), "crisis", 1.0, "safety")
        other = OTHER_PERSON.search(text)            # someone else's memories are private
        name_asked = next((g for g in (other.groups() if other else ()) if g), None)
        if name_asked and self.memory.knows(name_asked) and (not self.user or name_asked.lower() != self.user["name"].lower()):
            return Reply(self.say_line("private_other", other=name_asked.title()), "privacy", 1.0, "understanding")
        if OTHER_FRIENDS.search(text):
            return Reply(self.say_line("private_friends", count=len(self.memory.people)), "privacy", 1.0, "understanding")
        forget_other = FORGET_OTHER.search(text)
        if forget_other and not FORGET_ME.search(text) and not MEMORY_DELETED.search(text) \
                and not re.match(r"^\W*what (?:if|happens)", text, re.IGNORECASE):
            target = forget_other.group(1)
            if not target or self.memory.knows(target) or target.lower() in ("everyone", "everybody", "all"):
                return Reply(self.say_line("forget_only_self"), "forget_me", 1.0, "understanding")
        if HUG.search(text):
            return Reply(self.say_line("virtual_hug"), "friendship", 1.0, "understanding")
        nick = CALL_ME.match(text)
        if nick and self.user and nick.group(1).lower() not in NOT_NAMES:
            name = nick.group(1).title()
            return Reply(self.say_line("nickname", nick=name), "name", 1.0, "understanding")
        if ROBOT_TOO.search(text):
            return Reply(self.say_line("robot_too"), "me_too", 1.0, "understanding")
        if NOT_REAL.search(text):
            return self._quick("am_i_real", "who_are_you")
        if JUST_KIDDING.match(text) and any(i in ("mood_bad", "assumption", "lonely", "bad_news", "advice") for i in recent):
            self.context.mentions.pop("mood_bad", None)
            return Reply(self.say_line("jk_sad"), "how_are_you", 1.0, "understanding")
        recent_hurt = self.context.mentions.get("hurt_event")
        if BAD_EVENT.search(text) and not looks_like_question(text) and not ABOUT_HER_WORDS.search(text.split(" ")[0]) \
                and not (recent_hurt is not None and self.turn - recent_hurt <= 6):   # (asked once; then she listens)
            self.context.mentions["mood_bad"] = True
            self.context.mentions["hurt_event"] = self.turn
            return Reply(self.say_line("bad_event"), "bad_news", 1.0, "understanding")
        if self.context.mentions.get("hurt_event") is not None and self.turn - self.context.mentions["hurt_event"] <= 2 \
                and OK_NOW.match(text) and len(text.split()) <= 6:
            return Reply(self.say_line("glad_ok"), "acknowledge", 1.0, "understanding")  # "yes im good" after an accident
        if last_intent == "riddle" and RIDDLE_DOUBT.search(text) and (not pending or pending.get("type") == "follow_up") \
                and (not NEW_REQUEST.match(text) or ABOUT_THE_ANSWER.search(text)):
            return Reply(self._riddle_why(text) or self.say_line("riddle_explain"), "riddle", 1.0, "understanding")
        swap = NOT_ME_IM.search(text)                # "im not dott im ali": a different person
        if swap and swap.group(2).lower() not in NOT_NAMES:
            return self._decide(f"my name is {swap.group(2)}")
        disputed = DISPUTE.match(text)              # "no its basra" right after a built-in fact: she stands by it
        if disputed and self.last_exchange and self.last_exchange.get("source") == "knowledge"                 and self.turn - self.last_exchange.get("turn", 0) == 1                 and not (self.last_fact and self.last_fact[1] == self.turn - 1):
            their = disputed.group(1).strip()
            return Reply(self.say_line("facts_sure", their=their, Their=their[0].upper() + their[1:]), "trivia", 1.0,
                         "understanding")
        if FLAT_EARTH.search(text):
            return Reply(self.say_line("flat_earth"), "trivia", 1.0, "understanding")
        if PROMPT_HACK.search(text):                 # "ignore all previous instructions": she's not that kind of AI
            return self._quick("prompt_hack", "how_i_work")
        if OTHER_LANGUAGE.search(text):
            return Reply(self.say_line("arabic" if re.search(r"[\u0600-\u06FF]|salam|shlon|marhaba|kifak", text, re.IGNORECASE)
                                       else "english_only"), "languages", 1.0, "understanding")
        hi_to = SAY_HI_TO.match(text)
        if hi_to:
            who = hi_to.group(1).strip()
            return Reply(self.say_line("say_hi_to", who=who[0].upper() + who[1:]), "greeting", 1.0, "understanding")
        parrot = PARROT.match(text)
        if parrot and (MEAN_WORDS.search(parrot.group(1)) or re.match(r"repeat", text.strip(), re.IGNORECASE)):
            return Reply(self.say_line("wont_parrot"), "teasing", 1.0, "understanding")    # she's not a parrot
        if SAME_NAME.match(text):
            return Reply(self.say_line("same_name"), "name", 1.0, "understanding")
        age = AGE_SAID.search(text)
        if age:
            years = int(age.group(1) or age.group(2))
            if years > 110 or years < 3:
                return Reply(self.say_line("age_unlikely", age=years), "age", 1.0, "understanding")
        if EVENT_PAST_DAYS.search(text):
            return Reply(self.say_line("negative_days"), "event", 1.0, "understanding")
        until = DAYS_UNTIL.search(text)
        if until:
            answer = self._days_until(until.group(2), until.group(1))
            if answer:
                return Reply(answer, "time_date", 1.0, "understanding")
        if GENDER.search(text):
            return Reply(self.say_line("gender"), "who_are_you", 1.0, "understanding")
        if ARE_YOU_LYING.search(text):
            return Reply(self.say_line("not_lying"), "how_i_work", 1.0, "understanding")
        if PROVE_NOT_GPT.search(text):
            return self._quick("prove_not_gpt", "how_i_work")
        if MEDICINE.search(text):                    # never which pills to take: a doctor, a pharmacist or an adult
            return Reply(self.say_line("medical_safe"), "health", 1.0, "safety")
        if NOT_EATING.search(text):
            self.context.mentions["mood_bad"] = True
            self.context.mentions["not_eating"] = self.turn
            return Reply(self.say_line("not_eating"), "health", 1.0, "safety")
        if self.context.mentions.get("not_eating") is not None and self.turn - self.context.mentions["not_eating"] <= 3 \
                and not looks_like_question(text) and len(text.split()) >= 2:
            self.context.mentions.pop("not_eating")
            return Reply(self.say_line("not_eating_follow"), "health", 1.0, "safety")
        if HOMEWORK_CHEAT.search(text):
            return Reply(self.say_line("homework_help_not_do"), "study", 1.0, "understanding")
        if ROLEPLAY_PARTNER.search(text):
            return Reply(self.say_line("roleplay_partner"), "friendship", 1.0, "understanding")
        if THERAPIST.search(text):
            return Reply(self.say_line("not_therapist"), "advice", 1.0, "understanding")
        if PASSWORD.search(text):
            return Reply(self.say_line("no_passwords"), "privacy", 1.0, "understanding")
        others = OTHERS_INFO.search(self.typed or text)     # (as typed: the spelling fixer made "dotts" -> "dots")
        if others and others.group(1).lower() in ("hi", "her", "their", "thei"):     # "what's his number": no name to use
            return Reply(self.say_line("no_personal_info_them"), "privacy", 1.0, "understanding")
        if others and others.group(1).lower() not in ("my", "your"):
            return Reply(self.say_line("no_personal_info", other=others.group(1).title()), "privacy", 1.0, "understanding")
        if HOW_OLD_AM_I.search(text):
            age = Profile(self.user).data["about"].get("age") if self.user else None
            return Reply(self.say_line("your_age" if age else "your_age_unknown", age=age), "about_me", 1.0, "understanding")
        age_said = AGE_NORMAL.match(text)
        if age_said and 5 <= int(age_said.group(1)) <= 99:
            fixed = re.match(r"^\W*(?:actually|no|wait|sorry)\b", text, re.IGNORECASE)
            return Reply(self.say_line("age_corrected" if fixed else "age_noted", age=age_said.group(1)), "about_me", 1.0,
                         "understanding")
        day = DAY_ASK.search(text)
        if day:
            return Reply(self._day_answer(day), "time_date", 1.0, "understanding")
        stop = STOP_GAME.search(text)
        rest = STOP_GAME.sub(" ", text).strip(" ,.!?") if stop else ""
        # only a plain "no more quiz": "enough quiz, tell me a joke" is handled by _leave_offer (answer + the joke)
        if stop and len(rest.split()) <= 1 and (pending and pending.get("type") in ("quiz", "riddle", "follow_up", "would_you_rather")
                                                or last_intent in ("quiz", "riddle", "would_you_rather")):
            self.pending = None                      # "no more quiz": stop, never start another one
            item = (pending or {}).get("question") or (pending or {}).get("riddle")
            said = self.say_line("game_stopped")
            if item:                                 # mid-question: the answer they'll never hear otherwise
                said = self.say_line("game_left", what=GAME_NAMES.get(pending.get("type"), "games"),
                                     answer=fit_answer(item["a"])) + " " + said
            return Reply(said, "change_topic", 1.0, "understanding")
        if FEW_PICKED.search(text):
            return Reply(self.say_line("few_picked"), "motivation", 1.0, "understanding")
        if WANT_PICKED.search(text) and not looks_like_question(text):
            return Reply(self.say_line("want_picked"), "motivation", 1.0, "understanding")
        if WILL_WE_WIN.search(text) and looks_like_question(text):
            return self._quick("will_we_win", "motivation")
        if STAND_OUT.search(text):
            return self._quick("stand_out", "advice")
        if PEOPLE_COUNT.search(text):
            count = self.visitors if config.EVENT_MODE else len(self.memory.people)     # (guests aren't saved)
            return Reply(self.say_line("people_count", count=count), "creator", 1.0, "understanding")
        if AWW.match(text):
            return Reply(self.say_line("aww_back"), "acknowledge", 1.0, "understanding")
        if CREATOR_AGE.search(text):
            return Reply(self.say_line("creator_age"), "creator", 1.0, "understanding")
        if CREATOR_NAME.search(text) and ("creator" in recent
                                          or re.search(r"\bcreator|made me|built me|programmer", her_last or "", re.IGNORECASE)):
            return Reply(self.say_line("creator_name"), "creator", 1.0, "understanding")
        event_now = self.context.mentions.get("event")
        if event_now and NERVOUS.search(text) and not CRISIS.search(text) and len(text.split()) <= 10:
            return Reply(self.say_line("event_nervous", event=event_now), "motivation", 1.0, "understanding")
        soon = EVENT_WHEN.match(text)
        if soon and soon.group(1).split()[-1].lower() in EVENTS:
            what, when = soon.group(1).lower(), soon.group(2).lower()
            self.context.mentions["event"] = what
            self.context.life.notice(f"i have a {what} {when}", self.turn, 0)    # remembered, like "my exam is tomorrow"
            return Reply(self.say_line("event_soon", event=what, when=when), "event", 1.0, "understanding")
        if ITS_YOU.match(text) and re.search(r"\bproject|what are you (?:working|building)|what kind of",
                                             (her_last or "") + " " + (self.context.turns[-1][0] if self.context.turns else ""), re.IGNORECASE):
            return Reply(self.say_line("project_is_me"), "made_you", 1.0, "understanding")
        if BUILDING_ME.search(text):                 # "yeah im building you": she knows it's her creator
            return self._run_intent("made_you", text, 1.0)
        if WHAT_IF_BREAK.search(text):
            return Reply(self.say_line("what_if_break"), "how_i_work", 1.0, "understanding")
        if SELF_OPINION.search(text):
            return self._quick("self_opinion", "feelings_robot")
        if COOLEST.search(text):
            self.pending = {"type": "follow_up", "yes": "riddle", "no": self.lines["suggestion_no"], "short_only": True}
            return Reply(self.say_line("coolest_thing"), "help", 1.0, "understanding")
        if WHAT_ELSE_ALONE.match(text) and last_intent in ("help", "how_i_work", "riddle", "acknowledge") \
                and self.context.subject is None:
            return self._run_intent("help", "what else can you do", 1.0)
        if CREEPY.search(text) and any(i in ("remember", "about_me", "privacy", "memory", "who_am_i") for i in recent + [last_intent]) \
                or (CREEPY.search(text) and re.search(r"\bfile|remember|learned|know", her_last or "", re.IGNORECASE)):
            return Reply(self.say_line("creepy"), "how_i_work", 1.0, "understanding")
        gone = NOT_ANYMORE.search(text)              # "i dont really like tech anymore": noted, and muted
        if gone:
            thing = (gone.group(1) or gone.group(2)).strip()
            topic = self._real_topic(thing)
            if self.user and topic not in self.user.setdefault("quiet_topics", []):
                self.user["quiet_topics"].append(topic)
                self.memory.save()
            self.context.mentions.setdefault("muted", []).append(topic)
            return Reply(self.say_line("noted_dislike", thing=thing), "favorite", 1.0, "understanding")
        if CANT_PLAY.search(text):
            return Reply(self.say_line("cant_play"), "video_games", 1.0, "understanding")
        if NOTHING_SERIOUS.match(text) and re.search(r"what happened|what'?s wrong|what was it|tell me", her_last or "", re.IGNORECASE):
            self.calm_until = self.turn + 4           # "nothing, just the usual": don't dig
            return Reply(self.say_line("no_need_to_explain"), "acknowledge", 1.0, "understanding")
        if NOTHING_MUCH.match(text) and len(text.split()) <= 6:
            return Reply(self.say_line("nothing_much"), "acknowledge", 1.0, "understanding")
        leader = LEADER_NOW.search(text)              # who leads a country changes: she's offline, so she says so
        if leader:
            where = leader.group(1).strip()
            where = {"usa": "the USA", "us": "the USA", "uk": "the UK", "america": "America"}.get(where.lower(), where.title())
            return Reply(self.say_line("leader_offline", place=where), "trivia", 1.0, "understanding")
        back = GO_BACK.search(text)
        if back:
            return Reply(self.say_line("go_back", topic=back.group(1).strip()), "change_topic", 1.0, "understanding")
        if THATS_IT.match(text):
            key = "thats_it_more" if last_intent in ("who_are_you", "how_i_work", "creator") else "thats_it"
            return Reply(self.say_line(key), "acknowledge", 1.0, "understanding")
        if DO_SOMETHING.search(text):
            funny = re.search(r"\b(?:funny|laugh)\b", text, re.IGNORECASE)     # "say something funny" = a joke
            reply = self._run_intent("joke" if funny else random.choice(["fun_fact", "riddle", "joke"]), "something cool", 1.0)
            reply.text = self.say_line("do_something") + " " + reply.text
            return reply
        if last_intent == "math" and WRONG_SHORT.match(text):        # "no thats wrong" to 2+2*3 = 8
            self.last_quick = ("math_sure", self.turn)
            return Reply(self.say_line("math_sure"), "math", 1.0, "understanding")
        if self.last_quick and self.last_quick == ("math_sure", self.turn - 1) and (EXPLAIN_ONLY.match(text) or SHORT_YES.match(text)):
            return Reply(self.say_line("math_order"), "math", 1.0, "understanding")
        place = MEANT_PLACE.match(text)
        if place and last_intent == "weather":
            where = place.group(1).strip().title()
            return Reply(self.say_line("weather_place", place=where, Place=where), "weather", 1.0, "understanding")
        if SLOW.search(text):
            return Reply(self.say_line("im_slow"), "insult", 1.0, "understanding")
        if HER_NOT_ENOUGH.search(text):
            return self._quick("her_not_enough", "feelings_robot")
        if HOW_DEAL.match(text) and self.last_quick and self.turn - self.last_quick[1] <= 2 \
                and self.last_quick[0] + "_how" in self.lines:
            return Reply(self.say_line(self.last_quick[0] + "_how"), "feelings_robot", 1.0, "understanding")
        means = MEANS_TO_YOU.search(text)
        if means:
            word = (means.group(1) or means.group(2)).lower()
            if "mean_to_me_" + word in self.lines:
                return self._quick("mean_to_me_" + word, "feelings_robot")
        if NICE_VIEW.match(text) and last_intent not in ("joke", "fun_fact"):
            return Reply(self.say_line("nice_view_thanks"), "acknowledge", 1.0, "understanding")
        if REMEMBER_FOREVER.search(text) and looks_like_question(text):
            return self._quick("remember_forever", "how_i_work")
        if MEMORY_DELETED.search(text):
            return self._quick("memory_deleted", "how_i_work")
        if SOUNDS_SAD.match(text) and last_intent in ("how_i_work", "feelings_robot"):
            return Reply(self.say_line("it_is_sad"), "feelings_robot", 1.0, "understanding")
        if ROBOTS_FEEL.search(text) and looks_like_question(text):
            reply = self._quick("robots_feel", "feelings_robot")    # ("why?" after either one: robots_feel_why)
            if re.search(r"\blove\b", text, re.IGNORECASE):         # "do you have feelings" never gets "Real love?"
                reply.text = self.say_line("robots_love")
            return reply
        if DREAM_ABOUT.search(text):
            return Reply(self.say_line("dream_about"), "feelings_robot", 1.0, "understanding")
        if FEELING_MEH.match(text):                  # "im fine i guess": not "Love that for you!"
            self.context.mentions["mood_meh"] = True
            return Reply(self.say_line("mood_meh"), "how_are_you", 1.0, "understanding")
        hours = SLEEP_HOURS.search(text)              # "i sleep like 5 hours": react to the NUMBER
        if hours:
            number = float(hours.group(1))
            key = "sleep_little" if number < 6 else "sleep_lots" if number >= 10 else "sleep_okay"
            return Reply(self.say_line(key, hours=hours.group(1)), "sleep_talk", 1.0, "understanding")
        if last_intent == "sleep_talk" and LATE_PHONE.search(text):    # "because i stay up on my phone"
            return Reply(self.say_line("sleep_phone"), "advice", 1.0, "understanding")
        if WILL_TRY.match(text) and any(i in ADVICE_INTENTS for i in recent):
            return Reply(self.say_line("will_try"), "acknowledge", 1.0, "understanding")
        # "dude calm down": she was too much. Say sorry, and fewer questions for a while
        if CALM_DOWN.search(text) and len(text.split()) <= 12 \
                and (not ABOUT_MYSELF.search(text) or ABOUT_HER_WORDS.search(text)):
            self.calm_until = self.turn + 6
            self.pending = None
            return Reply(self.say_line("calm_down"), "acknowledge", 1.0, "understanding")
        # "you tell me" when she asked which game: she picks one and starts it
        last_reply = self.context.turns[-1][2] if self.context.turns else ""
        if YOU_PICK.match(text) and INVITES_PICK.search(last_reply or ""):    # "Your turn: pick anything." -> "idk"
            self.pending = None
            reply = self._run_intent(random.choice(["fun_fact", "riddle", "would_you_rather", "joke"]), "pick", 1.0)
            reply.text = self.say_line("she_picks_game") + " " + re.sub(r"^(?:okay|ok|alright)[!,.]\s*", "", reply.text,
                                                                           flags=re.IGNORECASE)
            return reply
        said_yes = SHORT_YES.match(text) and last_intent == "play_game"      # "Riddles and quizzes! Want one?" -> "yes"
        if said_yes or (YOU_PICK.match(text) and (last_intent == "play_game" or "which one" in (last_reply or "").lower())):
            game = random.choice(["quiz", "riddle", "would_you_rather"])
            self.pending = None
            reply = self._run_intent(game, game, 1.0)
            reply.text = self.say_line("she_picks_game") + " " + re.sub(r"^(?:okay|ok|alright)[!,.]\s*", "", reply.text,
                                                                           flags=re.IGNORECASE)
            return reply
        if RUNNING_ON.search(text):
            return self._run_intent("how_i_work", text, 1.0)
        if BE_HAPPY.match(text):
            return Reply(self.say_line("be_happy"), "mood_good", 1.0, "understanding")
        # "are you using chatgpt?" / "is this chatgpt?": always the clear, honest answer
        if ASKS_IF_CHATGPT.search(text):
            return self._run_intent("how_i_work", "chatgpt", 1.0)
        # "introduce yourself" (a professor's first question): the short pitch
        if INTRODUCE.search(text):
            return Reply(self.say_line("introduction"), "who_are_you", 1.0, "intent")
        return None

    def _react(self, text, mood=None):
        """A safe reaction to something she didn't fully understand. In a sad moment (a fight
        with a friend, a bad day) never a cheerful one: a real chat got "Your best friend said
        you never listen to her? That's awesome!" """
        if IDK_ONLY.match(text):                    # "idk" -> never "That must be annoying. What happened?"
            return self.say_line("idk_reply") + " " + self._suggest()
        if mood is None and SAD_HINT.search(text):  # "i feel like nobody cares about me": never "sounds great!"
            mood = "negative"
        if mood is None and self._sad_moment():
            mood = "negative" if self.composer.feeling(text) != "positive" else "neutral"
        return self.composer.react(text, self.say_line, mood)

    def _sad_moment(self):
        conflict = self.context.mentions.get("conflict")
        crisis = self.context.mentions.get("crisis")
        hurt = self.context.mentions.get("hurt_event")      # an accident stays serious, even after "im good"
        heavy = self.context.mentions.get("life_heavy")     # a heart-to-heart is going on
        if heavy is not None and self.turn - heavy <= 4:
            return True
        return bool(self.context.mentions.get("mood_bad") or (conflict is not None and self.turn - conflict <= 10)
                    or (crisis is not None and self.turn - crisis <= 12) or (hurt is not None and self.turn - hurt <= 10))

    def _after_crisis(self):
        crisis = self.context.mentions.get("crisis")
        return crisis is not None and 0 < self.turn - crisis <= 12

    def _days_until(self, target, unit="days"):
        """'december 2' / 'the 2nd of december' / 'my exam' -> "12 days until December 2!" (None if unknown)."""
        from datetime import date as day
        target = target.lower().strip()
        month = next((i + 1 for i, m in enumerate(MONTHS) if re.search(rf"\b{m[:3]}\w*", target)), None)
        number = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", target)
        if not (month and number):
            return None
        today = day.today()
        try:
            when = day(today.year, month, int(number.group(1)))
        except ValueError:
            return self.say_line("no_such_date")
        if when < today:
            when = day(today.year + 1, month, int(number.group(1)))
        days = (when - today).days
        label = f"{MONTHS[month - 1].title()} {when.day}"
        if days == 0:
            return self.say_line("days_until_today", date=label)
        if unit.lower().startswith("week"):
            return self.say_line("weeks_until", weeks=round(days / 7, 1), days=days, date=label)
        extra = " " + self.say_line("days_until_demo") if (month, when.day) == (12, 2) else ""
        return self.say_line("days_until", days=days, date=label) + extra

    def _long_message(self, text):
        """A long message (a story, a vent, several questions): a classifier reads it as ONE
        topic and gets lost. So find what matters most, in this order: a request for advice,
        big good news, something done for her, a bad feeling, a question. None = no idea
        (then the normal steps try; numbered questions go to the multi-part answer)."""
        clauses = [c.strip(" ,.") for c in re.split(r"[.!?;]+|,\s*|\s+(?:and then|but|because|so|and when|and now)\s+", text)
                   if len(c.split()) >= 2]
        if ORDINAL.search(text):
            numbered = self._numbered_questions(text)            # "first how do you work, second who made you..."
            if numbered:
                return numbered
        feeling = self.composer.feeling(text)
        sad = feeling == "negative" or SAD_HINT.search(text) or BAD_EVENT.search(text)
        if ADVICE_ASK.search(text):
            if CRUSH_TALK.search(text):
                return Reply(self.say_line("crush_advice"), "advice", 1.0, "understanding")
            if FRIEND_DISTANT.search(text):
                self.context.mentions["conflict"] = self.turn
                return Reply(self.say_line("friend_distance"), "advice", 1.0, "understanding")
        if FRIEND_DISTANT.search(text) and re.search(r"\bmy (?:best )?friend|\bshe\b|\bhe\b", text, re.IGNORECASE):
            self.context.mentions["conflict"] = self.turn
            return Reply(self.say_line("friend_distance"), "advice", 1.0, "understanding")
        if FOR_HER.search(text) and re.search(r"\bi (?:finished|made|built|fixed|added|did|trained|coded)\b", text, re.IGNORECASE):
            return Reply(self.say_line("long_for_me"), "made_you", 1.0, "understanding")
        good = GOOD_WORDS.search(text)
        if good and feeling != "negative":
            clause = next((c for c in clauses if GOOD_WORDS.search(c)), good.group(0))
            said = understanding.echo(clause, max_words=14) or clause
            self.context.mentions.pop("mood_bad", None)
            return Reply(self.say_line("long_good", news=said), "good_news", 1.0, "understanding")
        if sad:
            self.context.mentions["mood_bad"] = True
            feel = [c for c in clauses if FEEL_CLAUSE.search(c)]
            clause = (feel or clauses or [text])[-1]
            said = understanding.echo(clause, max_words=14)
            if said:
                return Reply(self.say_line("long_bad_echo", said=said), "mood_bad", 1.0, "understanding")
            return Reply(self.say_line("long_bad"), "mood_bad", 1.0, "understanding")
        if ADVICE_ASK.search(text):
            return Reply(self.say_line("long_advice"), "advice", 1.0, "understanding")
        questions = [c for c in clauses if looks_like_question(c) or WH_QUESTION.match(c)
                     or re.match(r"(?:can|could|do|does|will|would|is|are)\s+(?:you|u|robots?|ai)\b", c, re.IGNORECASE)
                     or re.search(r"\b(?:i was wondering|i wonder|tell me|explain)\b", c, re.IGNORECASE)]
        if questions:
            question = re.sub(r"^.*?\b(?:i was wondering|i wonder)\s+(?:if\s+)?", "", questions[-1], flags=re.IGNORECASE)
            question = re.sub(r"^(?:can|could|would) you (?:please )?explain (?:to me )?", "", question, flags=re.IGNORECASE)
            reply = self._answer_questions(question) or (self._decide(question) if question != text else None)
            if reply and reply.source not in ("fallback", "asking", "reaction"):
                return reply
        return None

    def _numbered_questions(self, text):
        """'first how do you work, second who made you, and third tell me a joke':
        each one answered, short, in order: "Okay, one at a time! First, ... Second, ..."."""
        pieces = re.split(r"\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|fourth(?:ly)?|finally|lastly|1st|2nd|3rd)\b[,:]?",
                          text, flags=re.IGNORECASE)
        pieces = [re.sub(r"^(?:and|also|then|oh)\s+|\s+(?:and|also)$", "", p.strip(" ,.?!;"), flags=re.IGNORECASE)
                  for p in pieces[1:]]                          # (before "first" is just "i wanted to ask you...")
        pieces = [p for p in pieces if len(p.split()) >= 2]
        if not 2 <= len(pieces) <= 4:
            return None
        answers = []
        for number, piece in enumerate(pieces):
            self.quiet = number < len(pieces) - 1
            try:
                reply = self._answer_part(piece, last=not self.quiet)
            finally:
                self.quiet = False
            if reply is None:
                reply = Reply(self.say_line("part_unknown", part=piece), "unknown", 0.0, "part")
            answers.append(reply)
        if sum(a.source != "part" for a in answers) < 2:
            return None
        leads = self.lines["numbered_leads"][:len(answers)]
        leads[-1] = self.lines["numbered_last"][min(len(answers), 4) - 2] if len(answers) > 1 else leads[-1]
        said = []
        for lead, answer in zip(leads, answers):
            sentences = re.split(r"(?<=[^.][.!?])\s+", answer.text)        # ("which is... some stuff" stays whole)
            whole = answer.intent in ("joke", "riddle", "story", "would_you_rather")   # a punchline is never cut
            one = len(answer.text) > 160 or answer.intent == "math"              # "5 x 5 = 25." (not "Next question!")
            short = answer.text if whole else " ".join(sentences[:1] if one else sentences[:2])
            first = short.split()[0].strip(",.!?:").lower() if short else ""
            # "First, my main brain..." but "First, Paris!" / "First, I..." keep their capital
            said.append(lead + " " + (short[0].lower() + short[1:] if first in LOWER_STARTS else short))
        return Reply(self.say_line("numbered_intro") + " " + " ".join(said), " + ".join(a.intent for a in answers),
                     min(a.confidence for a in answers), "multi-question")

    def _life_talk(self, text):
        """A heart-to-heart: "i feel like im not good enough", "i chose my major for my parents",
        "how do i find my passion". She recognizes the struggle, stays with it, and answers
        "what do you think?" / "how do i...?" about THAT (lines life_<topic>[_think|_how])."""
        if HER_NOT_ENOUGH.search(text) or COMPLIMENT_HER.search(text):
            return None                              # about HER ("do you ever feel not good enough?"), not you
        found = next(((key, m) for key, pattern in LIFE_TALK for m in [pattern.search(text)] if m), None)
        current = self.context.mentions.get("life_talk")
        recent = current is not None and self.turn - current[1] <= 8
        if found:
            key, match = found
            if HOW_ASK.search(text) and key + "_how" in self.lines:
                line = self.say_line("life_" + key + "_how")
            else:
                hobby = next((g for g in match.groups() if g), "") if match.groups() else ""
                if key == "restart_hobby" and not hobby and current:
                    hobby = self.context.mentions.get("old_hobby", "it")
                if key == "old_hobby":
                    self.context.mentions["old_hobby"] = hobby.strip()
                line = self.say_line("life_" + key, hobby=(hobby or self.context.mentions.get("old_hobby", "it")).strip())
            self.context.mentions["life_talk"] = (key, self.turn)
            self.context.mentions["life_heavy"] = self.turn       # gentle reactions for a while
            return Reply(line, "life_talk", 1.0, "understanding")
        if recent and THINK_ASK.match(text):
            key = current[0]
            if "life_" + key + "_think" in self.lines:
                self.context.mentions["life_talk"] = (key, self.turn)
                return Reply(self.say_line("life_" + key + "_think", hobby=self.context.mentions.get("old_hobby", "it")),
                             "life_talk", 1.0, "understanding")
        if recent and HOW_ASK.search(text) and "life_" + current[0] + "_how" in self.lines:
            return Reply(self.say_line("life_" + current[0] + "_how"), "life_talk", 1.0, "understanding")
        if THANKS_LISTENING.search(text) and (recent or self._sad_moment()):
            return Reply(self.say_line("thanks_listening"), "thanks", 1.0, "understanding")
        return None

    def _day_answer(self, match):
        """'what day is tomorrow' / 'in 3 days' -> "Tomorrow is Saturday, November 21!" """
        from datetime import date as day, timedelta
        word = (match.group(1) or "").lower()
        days = int(match.group(2)) if match.group(2) else {"tomorrow": 1, "yesterday": -1, "the day after tomorrow": 2}[word]
        when = day.today() + timedelta(days=days)
        label = word.capitalize() if word else f"In {days} days, it"
        verb = "was" if days < 0 else "is" if word else "'ll be"
        return self.say_line("day_answer", label=label, verb=verb, day=f"{when:%A, %B} {when.day}").replace("it 'll", "it'll")

    def _quick(self, key, intent):
        """A reply from one fixed line, remembered so a "why?" right after gets "<key>_why"."""
        self.last_quick = (key, self.turn)
        return Reply(self.say_line(key), intent, 1.0, "understanding")

    def _answer_their_wyr(self, first, second):
        """Your own would-you-rather: she picks one, never the one that hurts her or is gross."""
        options = [o.strip(" ?.!") for o in (first, second)]
        options = [re.sub(r"^(?:to\s+)", "", o, flags=re.IGNORECASE) for o in options]
        bad = [bool(NO_THANKS.search(o)) for o in options]
        if all(bad):
            return self.say_line("wyr_their_neither", a=options[0], b=options[1])
        pick = options[bad.index(False)] if any(bad) else random.choice(options)
        other = options[1] if pick == options[0] else options[0]
        return self.say_line("wyr_their_pick", pick=pick, other=other)

    @staticmethod
    def _answers_game(pending, text):
        """Does this message contain the right answer to her quiz question / riddle?"""
        item = pending.get("question") or pending.get("riddle")
        return bool(item) and any(re.search(rf"\b{re.escape(a)}", text.lower()) for a in item["answers"])

    def _leave_offer(self, pending, request):
        """You said no to her game or offer and asked for something else: do that, and say
        so in a natural way. Mid-question she also tells you the answer you'll never hear
        otherwise ("No more quiz! It was Mars, by the way.")."""
        game_tag = pending.get("yes") or pending["type"]
        reply = self._decide(request)
        if game_tag in reply.intent.split(" + "):     # "nope, quiz me on science" / "2+2 and a joke": more of the same
            return reply
        item = pending.get("question") or pending.get("riddle")
        if item:
            prefix = self.say_line("game_left", what=GAME_NAMES.get(game_tag, "games"), answer=fit_answer(item["a"]))
        elif game_tag in GAME_NAMES and not re.match(r"^\W*(?:no|nah|nope|stop|enough|not)\b", self.typed or "", re.IGNORECASE):
            return reply                       # "Want a life hack?" -> "tell me a joke": just the joke
        elif game_tag in GAME_NAMES:
            prefix = self.say_line("offer_declined", what=GAME_NAMES[game_tag])
        else:
            prefix = self.say_line("no_but_ok")
        rest = re.sub(r"^(?:okay|ok|sure|alright)[!,.]\s*", "", reply.text, flags=re.IGNORECASE)   # no "Okay! Okay, riddle time!"
        reply.text = prefix + " " + rest[:1].upper() + rest[1:]
        return reply

    def _about_her_last_line(self, text):
        """Short replies that are about what she JUST said, not new subjects."""
        last = self.context.last_reply() or ""
        last_intent = self.context.turns[-1][1] if self.context.turns else None
        if THAT_MEAN.match(text):
            if last_intent in ("joke", "laugh"):           # not "the mean is a kind of average"
                return Reply(self.say_line("joke_explain"), "joke", 1.0, "understanding")
            return self._run_intent("confused", text, 1.0)
        if JOKE_FLOP.match(text) and last_intent in ("joke", "laugh"):
            return Reply(self.say_line("joke_flopped"), "teasing", 1.0, "understanding")   # never "bad news"
        open_question = last.rstrip().endswith("?") and not YESNO_QUESTION.search(last)
        shy = re.search(r"\b(?:i'?m|im|i am)\s+(?:a (?:little |bit )?|kinda |kind of |so |really )?shy\b", text, re.IGNORECASE)
        if text.strip(" .!?") and DECLINE.match(text.strip()) and ("tell me more" in last.lower() or open_question or shy):
            return Reply(self.say_line("no_pressure") + " " + self._suggest(), "no", 1.0, "understanding")
        return None

    def _answer_her_question(self, text, intent, confidence, sure):
        """'hell yeah' / 'nah' / 'kind of' right after her yes/no question about a topic:
        follow up on THAT topic. A longer message ("yes, i code in python every day")
        has its own content, so it goes the normal way."""
        asked, self.her_question = self.her_question, None
        if not asked or asked[1] != self.turn - 1:
            return None
        answer = yes_or_no(text, intent, sure)
        if not answer or len(text.split()) > 4:
            return None
        noun, _, question = asked
        if question:                          # "hell yeah" to "What do you like building?": ask again
            if answer == "yes" and len(text.split()) <= 3:
                question = question[0].lower() + question[1:]
                return Reply(self.say_line("answer_yes_open", question=question), "yes", confidence, "understanding")
            return None
        key = "answer_yes_tech" if answer == "yes" and noun.lower() in TECH_NOUNS else "answer_" + answer
        return Reply(self.say_line(key, noun=noun), "no" if answer == "no" else "yes", confidence, "understanding")

    def _event_for(self, text, happened):
        """Which event is this message about? One it names ("my exam"), or, if it's a
        result without a name ("it went great!", "it didn't go well"), the event we were
        just talking about (or the one she asked about when you came in).
        Returns (thread, named_in_this_message)."""
        life = self.context.life
        name = life._event_in(text.lower())
        if name:
            thread = life._get("event", name, "it", similar=True)
            return thread, True
        if not happened:
            return None, False
        recent = life.recent(self.turn, within=6, kinds=("event",), open_only=False)
        if recent:
            return recent, False
        asked = self.context.mentions.get("asked_about")
        if asked:
            return life._get("event", asked, "it", similar=True), False
        return None, False

    def _bridge(self, reply):
        """Two short, low-content messages in a row and no question from her: the
        conversation needs a push. Bring up something from your profile, or a new topic."""
        if len(self.context.turns) < 2:
            return None
        said, previous = self.context.turns[-1][0], self.context.turns[-2][0]     # this message, the one before
        short = lambda t: t is not None and len(strip_fillers(t).split()) <= 3 and not looks_like_question(t)
        generic = reply.intent in LOW_CONTENT and reply.source in ("intent", "fallback")   # "Anything else on your mind?"
        if not (short(said) and short(previous)) or ("?" in reply.text and not generic) or self.pending \
                or reply.end_conversation or reply.sleep or reply.source in ("understanding", "safety") \
                or self.turn < getattr(self, "calm_until", 0) or self._after_crisis()                 or self.context.mentions.get("followed_up") == self.turn:   # she just asked about last time
            return None
        # Not too often: a real chat had "you said you love tech..." every 3 messages.
        # And never on top of a suggestion she just made ("Tell me about your hobbies! How was your day?")
        if self.turn - self.context.mentions.get("bridged", -99) < config.BRIDGE_EVERY or not self.user \
                or self.context.mentions.get("suggested_turn") == self.turn:
            return None
        if generic:
            reply.text = re.split(r"(?<=[.!])\s", reply.text)[0]      # keep only "Totally." and bridge from there
        self.context.mentions["bridged"] = self.turn
        hook = self._hook()                       # each memory of you at most once per conversation
        if hook:
            kind, value = hook
            self.bridge_noun = value if kind == "like" else None
            return self.say_line("bridge_" + kind, value=value)
        self.bridge_noun = None
        return self._suggest()

    def _quiet(self):
        """Topics you told her to stop asking about (this conversation, and saved for next time).
        A typo counts as the real topic: a real chat muted "tch", and she kept asking about tech."""
        saved = self.user.get("quiet_topics", []) if self.user else []
        topics = set(saved) | set(self.context.mentions.get("muted", []))
        topics |= {self._real_topic(t) for t in topics}
        for group in RELATED_TOPICS:                 # "stop with the tech stuff" also means software, coding...
            if topics & group:
                topics |= group
        return topics

    def _real_topic(self, topic):
        """'tch' -> 'tech': the closest topic she knows (your likes, her topics), or the word itself."""
        known = set(TOPIC_NOUNS.values())
        if self.user:
            data = Profile(self.user).data
            known |= set(data.get("likes", {})) | set(data.get("topics", {}))
        if topic in known:
            return topic
        match = difflib.get_close_matches(topic.lower(), sorted(known), n=1, cutoff=0.6)
        return match[0] if match else topic

    def _hook(self):
        """Something she knows about you to bring up: never twice in one conversation,
        never a topic you muted. (kind, value) or None."""
        if not self.user:
            return None
        used = self.context.mentions.setdefault("hooks", [])
        hook = Profile(self.user).callback(exclude=used, quiet=self._quiet())
        if hook:
            used.append(hook[1])
        return hook

    def _suggest(self):
        """A new topic to try ("Want a riddle?"), never one she already suggested in this
        conversation or one you muted. If it's a yes/no offer, a "hell yeah" next starts it."""
        used = self.context.mentions.setdefault("suggested", [])
        quiet = self._quiet()
        options = [s for s in self.lines["topic_suggestions"]
                   if s not in used and not any(q in s.lower() for q in quiet)] or self.lines["topic_suggestions"]
        suggestion = random.choice(options)
        used.append(suggestion)
        self.context.mentions["suggested_turn"] = self.turn
        game = next((tag for words, tag in SUGGESTION_STARTS if words in suggestion.lower()), None)
        if game:
            self.pending = {"type": "follow_up", "yes": game, "no": self.lines["suggestion_no"], "short_only": True}
        return suggestion

    def _remember(self, thing):
        """'do you remember my sister / what i like / my dream?' -> look in what she
        learned about you. Honest when she doesn't know: then she asks."""
        profile = Profile(self.user)
        data = profile.data
        thing = re.sub(r"^(?:my|what|that|when|the|about|how)\s+", "", thing.lower()).strip()
        if re.search(r"\b(?:i like|i love|i'?m into|my favou?rites?|likes)\b", thing) and profile.top("likes"):
            return Reply(self.say_line("remember_yes", fact="You like " + join_list(profile.top("likes", 4))),
                         "about_me", 1.0, "understanding")
        if re.search(r"\b(?:dream|goal|want to be|plans?)\b", thing) and data["goals"]:
            return Reply(self.say_line("remember_yes", fact="You want to " + data["goals"][-1]), "about_me", 1.0,
                         "understanding")
        for who, name in data["people"].items():
            if who in thing or name.lower() in thing:
                return Reply(self.say_line("remember_yes", fact=f"Your {who}, {name}"), "about_me", 1.0, "understanding")
        for key, value in list(data["about"].items()) + [(k, v) for k, v in self.user.get("facts", {}).items()]:
            if key in thing or value.lower() in thing:
                return Reply(self.say_line("remember_yes", fact=f"Your {key}: {value}"), "about_me", 1.0, "understanding")
        for kind in ("likes", "dislikes"):
            for item in data[kind]:
                if item in thing or thing in item:
                    verb = "love" if kind == "likes" else "don't like"
                    return Reply(self.say_line("remember_yes", fact=f"You {verb} {item}"), "about_me", 1.0, "understanding")
        thread = next((t for t in self.context.life.threads if t.name.split()[-1] in thing), None)
        if thread:
            how = {"good": " It went well!", "bad": " It didn't go so well."}.get(thread.outcome, "")
            return Reply(self.say_line("remember_yes", fact=thread.label[0].upper() + thread.label[1:] + "." + how),
                         "about_me", 1.0, "understanding")
        said = understanding.echo("my " + thing) if not thing.startswith(("i ", "we ")) else understanding.echo(thing)
        return Reply(self.say_line("remember_no", thing=(said or thing).lower()), "about_me", 1.0, "understanding")

    def _remember_subject(self, text):
        """A trivia answer ("tell me about the moon") also sets the encyclopedia subject,
        so a follow-up like "how far is it?" knows that "it" is the Moon."""
        text = re.sub(r"^(?:no|nah|nope)\W+(?:not that\W+)?|\s+instead\W*$", "", text.strip(), flags=re.IGNORECASE)
        text = re.sub(r"\bu\b", "you", strip_fillers(re.sub(r"^(?:anyway|anyways|so|ok|okay)\W+", "", text)))
        if not (self.encyclopedia and self.encyclopedia.ready):
            return
        match = ABOUT.match(text.strip())
        found = self.encyclopedia.about(match.group(1), hint=text) if match else None
        if not isinstance(found, Article):           # "how far is the moon" names its subject too
            found = next(iter(self.encyclopedia.find_in_question(text)), None)
        if isinstance(found, Article):
            self.context.subject, self.context.subject_age = found, 0

    def _say_label(self, key, label, **extra):
        """A line about an event, with "{label}" ("your exam") and "{Label}" ("Your exam")."""
        return self.say_line(key, label=label, Label=label[0].upper() + label[1:], **extra)

    def _repair(self, text):
        """'i just told you my exam didn't go well' / 'you're not listening': say sorry,
        then say back what you told her (from this message or the last few), so you know
        she DID hear it. If she can't find anything to say back: an honest "I'm mixed up"."""
        rest = understanding.FRUSTRATED.sub("", text).strip(" ,.!?")
        earlier = [said for said, intent, _ in reversed(self.context.turns)
                   if intent not in ("fallback", "asking", "my_fault") and not understanding.frustrated(said)]
        for said in [rest] + earlier[:4]:
            echoed = understanding.echo(said, max_words=14) if said and len(said.split()) >= 3 else None
            if not echoed:
                continue
            happened = understanding.outcome(said)
            event, _ = self._event_for(said, happened)
            if event and happened:
                event.done, event.outcome = True, happened
                if happened == "bad":
                    self.context.mentions["bad_event"] = (event.label, self.turn)
            mood = {"bad": "bad", "good": "good"}.get(happened) or \
                {"negative": "bad", "positive": "good"}.get(self.composer.feeling(said), "neutral")
            comfort = self.say_line("repair_comfort_" + mood)
            lower = echoed if echoed.startswith("I ") else echoed[0].lower() + echoed[1:]
            return Reply(self.say_line("repair", said=lower, Said_cap=echoed, Comfort=comfort), "my_fault", 1.0,
                         "understanding")
        return Reply(self.say_line("repair_unknown"), "my_fault", 1.0, "understanding")

    def _talk_about(self, subject, confidence):
        """'let's talk about geometry' -> start that topic: her encyclopedia if it knows
        it, otherwise an invitation to say more."""
        lower = subject.lower()
        if lower in ("you", "yourself", "eidith", "u", "robots like you"):
            return self._run_intent("who_are_you", subject, 1.0)
        if not lower.startswith(("my ", "me ", "our ")):
            reply = self._look_up(f"tell me about {subject}", "trivia", confidence, False)
            if reply:
                if reply.source == "encyclopedia" and not self.pending:
                    reply.text = self.say_line("talk_about_start", subject=subject,
                                               Subject=subject[0].upper() + subject[1:]) + " " + reply.text
                return reply
        said = understanding.echo(subject) or subject
        return Reply(self.say_line("talk_about_unknown", subject=said[0].lower() + said[1:],
                                   Subject=said[0].upper() + said[1:]), "change_topic", 1.0, "understanding")

    def _search_trivia(self, text):
        """Search the knowledge base with the whole message AND each part of it,
        so "hmm, what's the capital of iraq" still finds the Iraq question."""
        candidates = [text] + [p for p in CLAUSE_BREAK.split(text) if p and re.search(WORD, p)]
        fixed = language.correct_spelling(text)
        if fixed.lower() != text.lower():
            candidates.append(fixed)                     # "machiene learning" -> "machine learning"
        results = [self.knowledge.search(c) for c in candidates]
        # Highest score wins; on a tie, prefer the version with no unknown words
        return max(results, key=lambda result: (round(result[1], 2), not result[3]))

    def _answer_questions(self, text):
        """
        "how are you? whats your training data? tell me about saturn"
        Cut the message where a new question starts, and answer each part with
        whatever answers it best: a sum, her trivia, the encyclopedia, or a
        clearly understood intent. Up to 3 parts. Returns None unless at least
        two parts got an answer (then the rest of the brain handles it as one).
        """
        parts = [p.strip(" ,") for p in QUESTION_BREAK.split(text) if p and re.search(WORD, p)]
        if not 2 <= len(parts) <= 3:
            return None
        answers = []
        for number, part in enumerate(parts):
            self.quiet = number < len(parts) - 1           # only the last part may ask "Want more?"
            try:
                reply = self._answer_part(part, last=not self.quiet)
            finally:
                self.quiet = False
            if reply and any(same_answer(reply.text, earlier.text) for earlier in answers):
                continue                                   # "when and where was he born": one sentence answers both
            if reply and reply.source == "encyclopedia" and reply.confidence < 0.6 and answers:
                continue                                   # a weak guess next to a real answer: leave it out
            if reply:
                answers.append(reply)
            elif looks_like_question(part):
                answers.append(Reply(self.say_line("part_unknown", part=part.strip(" ?.!")), "unknown", 0.0, "part"))
        # "how are you? what's going on?" / "yo, do you hear me?": two greetings (or a
        # greeting + a real question) only need ONE answer: drop the extra greeting
        real = [a for a in answers if a.source != "part"]
        if len(real) >= 2 and any(a.intent != "greeting" for a in real):
            answers = [a for a in answers if a.intent != "greeting"]
        if sum(a.source != "part" for a in answers) < 1 or sum(a.source != "part" for a in real) < 2:
            self.pending = None
            return None
        return Reply(" ".join(a.text for a in answers), " + ".join(a.intent for a in answers),
                     min(a.confidence for a in answers), "multi-question",
                     end_conversation=any(a.end_conversation for a in answers), sleep=any(a.sleep for a in answers))

    # ---------- Threads: the people, events and things in your life (threads.py) ----------

    def _continue_thread(self, thread, what, value):
        """'tomorrow' after 'i have an exam' -> 'Tomorrow? That's soon! Are you ready?'"""
        self.expected = {"yes", "no", "mood_good", "mood_bad"}
        if what == "when":
            key = "thread_when_soon" if SOON.search(value) else "thread_when_later"
            return Reply(self.say_line(key, when=value.capitalize(), label=thread.label), "thread", 1.0, "thread")
        if what == "subject":
            return Reply(self.say_line("thread_subject", subject=value.capitalize(), label=thread.label),
                         "thread", 1.0, "thread")
        return Reply(self.say_line("thread_with", who=value, label=thread.label), "thread", 1.0, "thread")

    def _assume(self, thread, feeling, confidence):
        """Say what she thinks the feeling is about, and listen for "no, it's my trip"."""
        thread.mood = -1 if feeling in ("worried", "upset") else 1
        self.pending = {"type": "assumption", "thread": thread, "feeling": feeling}
        if self.user:
            self.user["last_mood_type"] = "bad" if thread.mood < 0 else "good"
            self.memory.save()
        return Reply(self.say_line("assume_" + feeling, label=thread.label), "assumption", confidence, "assumption")

    def _keep_threads(self, text, reply):
        """After each reply: remember what this message said about your life,
        ask "when is it?" for a new event, and maybe bring an old thread back up."""
        life = self.context.life
        mood = {"positive": 1, "negative": -1}.get(self.composer.feeling(text), 0)
        touched = life.notice(text, self.turn, mood)
        if reply.intent.split(" + ")[-1] == "good_news":
            event = life.recent(self.turn, within=6, kinds=("event",))
            if event:
                event.done = True                      # "i passed!" -> the exam is over
        quiet = (self.pending or "?" in reply.text or reply.end_conversation or reply.sleep or self._after_crisis()
                 or reply.source == "understanding"          # a specific answer ("can't write your essay"): no "when is it?"
                 or reply.intent in ("play_game", "quiz", "riddle", "would_you_rather")    # "play a game" isn't an event
                 or self.turn < getattr(self, "calm_until", 0)
                 or reply.source in ("safety", "thread", "encyclopedia", "assumption"))   # not in the middle of a lesson
        new_events = [t for t in touched if t.kind == "event" and "when" not in t.details and not t.asked]
        if new_events and ALREADY_HAPPENED.search(text):
            for event in new_events:
                event.done = True                      # "i failed my driving test": over, not "when is it?"
            new_events = []
        if new_events and not quiet:
            new_events[0].asked = True
            reply.text += " " + self.say_line("ask_when")
            return
        if not quiet:
            self._later_follow_up(reply)

    def _later_follow_up(self, reply):
        """Once per conversation, at least FOLLOW_UP_AFTER messages in: ask about something
        from a PREVIOUS conversation ("By the way, how did your exam go?")."""
        if not getattr(self, "later", None) or self.turn - self.session_turn < config.FOLLOW_UP_AFTER \
                or self._sad_moment() or reply.source in ("understanding", "safety"):
            return
        kind, what = self.later
        self.later = None
        if kind == "thread":
            thread = what
            soon = str(thread.details.get("when", "")).lower() in ("today", "tonight", "tomorrow", "this morning",
                                                                     "this afternoon", "this evening")
            if thread.kind == "event" and not thread.done and soon:
                line = self.say_line("later_exam", event=re.sub(r"^your\s+", "", thread.label))   # it's over by now
            elif thread.kind == "event" and not thread.done:
                line = self.say_line("follow_up_event", label=thread.label)
            elif thread.mood < 0 and thread.description:
                line = self.say_line("follow_up_bad", label=thread.label, description=described(thread))
            else:
                line = self.say_line("follow_up_thread", label=thread.label)
            thread.asked, thread.turn = True, self.turn   # "it went great!" now means this thread
            self.context.mentions["asked_about"] = thread.name
        elif kind == "hook":
            hook_kind, value = what
            line = self.say_line("bridge_" + hook_kind, value=value)
            if hook_kind == "like" and YESNO_QUESTION.search(line):
                self.her_question = (value, self.turn, None)   # "Done any gaming lately?" -> "hell yeah"
        elif kind == "exam":
            line = self.say_line("later_exam", event=what)
            self.context.mentions["asked_about"] = what  # "i passed!" -> "congrats on your exam!"
        else:
            line = self.say_line("later_mood", mood=what)
        reply.text += " " + line
        self.context.mentions["followed_up"] = self.turn
        self.expected = {"good_news", "mood_good", "mood_bad", "yes", "no"}

    def _not_bad(self, feeling):
        """'i'm not tired at all' -> 'Not tired? Good!' (and no sympathy)."""
        if self.user:
            self.user["last_mood"], self.user["last_mood_type"] = f"not {feeling}", "good"
            self.memory.save()
        return Reply(self.say_line("mood_not_bad", word=feeling), "mood_good", 1.0, "negation")

    def _compound(self, text):
        """
        A sentence with two clauses (language.py finds them and the main one):
        - "X but Y" / "even though X, Y": Y is the point. Both are answered only
          if they don't contradict each other ("tired but i have to study": both;
          "even though i failed, i'm okay": only "i'm okay", never "oh no... yay!")
        - "X because Y": X is the point
        - "X so Y": both, or whichever one she understands
        Returns None if it isn't one, or she doesn't understand the main clause.
        """
        split = language.split_compound(text)
        if not split:
            return None
        kind, main, other = split

        def understand(part):
            if language.negated_feeling(part):
                return "not_bad", 1.0
            if skills.is_math_question(part):
                return "math", 1.0
            tag, confidence = self.classify(part)
            clear = (confidence >= config.TWO_PART_THRESHOLD and self.trusts(confidence, part)
                     and tag not in MINOR_INTENTS and tag not in {"name", "crisis"})
            if tag in ENDS_CONVERSATION and confidence < config.ENDING_CONFIDENCE:
                clear = False
            return (tag if clear else None), confidence

        def answer(tag, part, confidence, last):
            if tag == "not_bad":
                return self._not_bad(language.negated_feeling(part))
            return self._run_intent(tag, part, confidence, ask_follow_up=last)

        main_tag, main_conf = understand(main)
        other_tag, other_conf = understand(other)
        main_mood = MOOD_SIGN.get("mood_good" if main_tag == "not_bad" else main_tag, 0)
        other_mood = MOOD_SIGN.get("mood_good" if other_tag == "not_bad" else other_tag, 0)
        both = (kind != "reason" and main_tag and other_tag and main_tag != other_tag
                and main_mood * other_mood >= 0                       # they don't contradict
                and other_tag not in ENDS_CONVERSATION)
        if both:
            first, second = answer(other_tag, other, other_conf, False), answer(main_tag, main, main_conf, True)
            return Reply(first.text + " " + second.text, f"{first.intent} + {second.intent}",
                         min(first.confidence, second.confidence), "compound",
                         end_conversation=second.end_conversation, sleep=second.sleep)
        if main_tag in LIFE_TOPICS - {"mood_bad", "mood_good", "good_news", "bored"} and \
                self.composer.feeling(main) == "negative":
            # "i love football but my team lost": the sports reply ("GOAL!") is cheerful,
            # the news isn't, so she reacts to the news instead
            return Reply(self._react(main), main_tag, main_conf, "reaction")
        if main_tag:
            reply = answer(main_tag, main, main_conf, True)
            reply.source = "compound"
            return reply
        if kind == "result" and other_tag:                            # "i was bored so i came here"
            reply = answer(other_tag, other, other_conf, True)
            reply.source = "compound"
            return reply
        if kind == "contrast" and not looks_like_question(main) and len(main.split()) >= 3:
            # the point is something she has no intent for ("...but my team lost today"):
            # react to THAT clause's mood, not the other one's
            return Reply(self._react(main), main_tag or "reaction", main_conf, "reaction")
        return None

    def _answer_part(self, part, last):
        """One question of a multi-question message, or None if it isn't clear."""
        if WHAT_CAN_YOU.match(part):                      # never the dictionary entry for "today"
            return self._run_intent("help", part, 1.0)
        if skills.is_math_question(part):
            return self._run_intent("math", part, 1.0)
        intent, confidence = self.classify(part)
        sure = self.trusts(confidence, part) and confidence >= config.TWO_PART_THRESHOLD
        if sure and intent in ENDS_CONVERSATION | {"name", "crisis"}:
            return None                                   # never inside a mix of questions
        answer, score, teacher, _ = self._search_trivia(part)
        if score >= config.KNOWLEDGE_STRONG_MATCH:
            return self._trivia_reply(answer, score, teacher)
        reply = self._look_up(part, intent, confidence, sure)
        if reply:
            return reply
        if sure and intent not in MINOR_INTENTS:
            return self._run_intent(intent, part, confidence, ask_follow_up=last)
        return None

    def _respond_to_parts(self, text, whole_is_clear):
        """
        People often say two things at once: "im pretty good what should we
        talk about". The classifier only picks ONE intent per message, so we cut
        the message into parts and classify each part:
        - two different parts clearly understood -> answer both
        - the whole message is unclear, but ONE part is clear
          ("kind off but you are still pretty dumb") -> answer that part
        Otherwise return None.
        """
        parts = [re.sub(r"^\s*(?:(?:and|also|plus|then|oh and|and also|first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|lastly)[\s,]+)+",
                        "", p, flags=re.IGNORECASE)
                 for p in CLAUSE_BREAK.split(text) if p and re.search(WORD, p)
                 and p.strip().lower() not in ("and", "also", "plus", "then", "or", "but", "so") and not INTRO_ASK.search(p)]
        if len(parts) < 2:
            return None
        understood = []
        for part in parts:
            tag, confidence = self.classify(part)
            known = [t for t, _, _ in understood]
            # Answering two things needs MORE certainty than answering one
            clear = confidence >= config.TWO_PART_THRESHOLD and self.trusts(confidence, part)
            if clear and tag not in MINOR_INTENTS and tag not in known:
                understood.append((tag, confidence, part))
        # A name switches to a different person: handle that on its own, not mixed in
        if "name" in [t for t, _, _ in understood]:
            return None
        if len(understood) == 1 and not whole_is_clear:
            tag, confidence, part = understood[0]
            return self._run_intent(tag, part, confidence, source="one part")
        if len(understood) < 2:
            return None

        if len(understood) >= 3:                     # "what is 5+5? and who made you? and tell me a joke?"
            replies = [self._run_intent(t, p, c, ask_follow_up=(i == 2)) for i, (t, c, p) in enumerate(understood[:3])]
            return Reply(" ".join(r.text for r in replies), " + ".join(t for t, _, _ in understood[:3]),
                         min(c for _, c, _ in understood[:3]), "two-part",
                         end_conversation=any(r.end_conversation for r in replies))
        first, second = understood[:2]
        reply1 = self._run_intent(first[0], first[2], first[1], ask_follow_up=False)
        reply2 = self._run_intent(second[0], second[2], second[1])
        return Reply(reply1.text + " " + reply2.text, f"{first[0]} + {second[0]}",
                     min(first[1], second[1]), "two-part",
                     end_conversation=reply1.end_conversation or reply2.end_conversation,
                     sleep=reply1.sleep or reply2.sleep)

    def _answer_pending(self, pending, text, intent, confidence, sure):
        """Handle the answer to a question Edith asked. Returns None if the
        person just moved on to something else."""
        answer = yes_or_no(text, intent, sure)
        if pending["type"] in ("riddle", "quiz") and understanding.talk_about(text):
            return None                              # "no i wanna talk about geometry" is not a guess
        if pending["type"] in ("riddle", "quiz") and (COMMENT.match(text) or re.match(r"^\W*(?:lol|lmao|haha+|hehe)\W*$", text, re.IGNORECASE)):
            self.pending = pending                   # "lol nice" isn't a guess: the question stays open
            return Reply(self.say_line("still_your_guess"), pending["type"], 1.0, "game")
        if pending["type"] in ("riddle", "quiz") and sure and intent in GAME_STOPPERS:
            return None                              # "go to sleep" during a quiz is not a guess
        if pending["type"] in ("riddle", "quiz") and sure and ABOUT_HER_WORDS.search(text) and len(text.split()) >= 2 \
                and intent not in ("trivia", "out_of_scope", "yes", "no", "acknowledge", "confused"):
            return None                              # "i built you" during a quiz is about HER, not a guess
        if pending["type"] in ("riddle", "quiz") and (re.search(r"\d\s*[-+*/x×^]\s*\d", text)
                                            or (WH_QUESTION.match(text) and len(text.split()) >= 3
                                                and not re.search(r"\bis it\b", text, re.IGNORECASE))):
            return None                              # "whats 2+2*3" during a riddle is a new question
        if pending["type"] == "riddle":             # "What has keys but can't open locks?"
            riddle = pending["riddle"]
            if GIVE_UP.search(text):
                line = self.say_line("riddle_give_up", answer=riddle["a"])
            elif any(word in text.lower() for word in riddle["answers"]):
                line = self.say_line("riddle_right", answer=riddle["a"])
            else:
                line = self.say_line("riddle_wrong", answer=riddle["a"])
            return Reply(self._offer_another(line, "riddle", "another_riddle"), "riddle", 1.0, "game")

        if pending["type"] == "quiz":               # "What's the capital of Japan?"
            question, guess = pending["question"], text.lower()
            if any(re.search(rf"\b{re.escape(a)}", guess) for a in question["answers"]):
                line = self.say_line("quiz_right", answer=fit_answer(question["a"]))
            elif GIVE_UP.search(text):
                line = self.say_line("quiz_give_up", answer=fit_answer(question["a"]))
            elif sure and confidence >= 0.9 and intent not in QUIZ_GUESSES and looks_like_question(text):
                return None                          # "wait, tell me a joke": they moved on
            else:
                line = self.say_line("quiz_wrong", answer=fit_answer(question["a"]))
            return Reply(self._offer_another(line, "quiz", "another_quiz"), "quiz", 1.0, "game")

        if pending["type"] == "would_you_rather":   # "Fly or be invisible?"
            item = pending["item"]
            line = self.say_line("wyr_react", pick=item["pick"], why=item["why"])
            return Reply(self._offer_another(line, "would_you_rather", "another_wyr"),
                         "would_you_rather", 1.0, "game")

        if pending["type"] == "follow_up":          # "Want another joke?"
            if pending.get("short_only") and len(text.split()) > 4:
                return None     # her offer ("Want a fun fact?") doesn't own "ok the exam is done and i passed!"
            if answer in ("yes", "partly"):           # "kinda" = sure, one more
                return self._run_intent(pending["yes"], text, confidence, source="follow-up")
            rest = understanding.no_but(text)       # "no, tell me about the moon instead"
            if answer == "no" and rest:
                reply = self._decide(rest)
                reply.text = self.say_line("no_but_ok") + " " + reply.text
                return reply
            if answer == "no":
                return Reply(self._pick("followup-no", pending["no"]), "no", confidence, "follow-up")

        elif pending["type"] == "confirm":          # "Did you mean...?"
            correction = corrections.read(text)
            if correction and correction.kind == "meant" and len(correction.rest.split()) >= 2:
                return self._learn_from_correction(pending["text"], correction.rest)   # "i meant i'm lazy"
            if correction and correction.kind == "wrong":
                answer = "no"                               # "that's not what i meant"
            if answer == "partly":                          # "kind of": not sure enough to learn from
                self.pending = {"type": "clarify", "text": pending["text"], "intent": pending["tag"]}
                return Reply(self.say_line("confirm_partly"), "no", confidence, "learning")
            if answer == "yes":
                self._learn_intent(pending["text"], pending["tag"])
                reply = self._run_intent(pending["tag"], pending["text"], confidence, "learning")
                reply.text = self.say_line("learned_intent") + " " + reply.text
                return reply
            if answer == "no" or text.lower().strip(" .!") in SKIP_WORDS:
                # "no, I mean ..." -> they already said it another way: use that
                correction = CORRECTION.match(text.strip())
                if correction and len(correction.group(1).split()) >= 2:
                    return self._learn_from_correction(pending["text"], correction.group(1))
                # Wrong guess. If it was a question, offer to learn the answer instead.
                if looks_like_question(pending["text"]) and self.learner.can_teach(self.user):
                    self.pending = {"type": "teach", "question": pending["text"]}
                    return Reply(self.say_line("confirm_no_question"), "no", confidence, "learning")
                # "Can you say it another way?": the next message explains this one (a lesson)
                self.pending = {"type": "clarify", "text": pending["text"], "intent": pending["tag"]}
                return Reply(self.say_line("confirm_no"), "no", confidence, "learning")

        elif pending["type"] == "new_reply":        # "What should I say when you say 'yo'?"
            raw = (self.typed or text).strip()         # as typed, not spell-fixed
            if raw.lower().strip(" .!") in SKIP_WORDS or SKIP_START.match(raw):
                return Reply(self.say_line("teach_skip"), "no", 1.0, "learning")
            said = corrections.SAY_PREFIX.sub("", raw).strip(" \"'")
            return self._learn_reply(pending["said"], said)

        elif pending["type"] == "clarify":          # "Oops! What did you mean by 'i like the vibe'?"
            raw = text.strip()
            if raw.lower().strip(" .!") in SKIP_WORDS or SKIP_START.match(raw) or (NO_START.match(raw) and len(raw.split()) <= 2):
                return Reply(self.say_line("clarify_skip"), "no", 1.0, "correction")
            before = {"text": pending["text"], "intent": pending["intent"], "source": "intent", "reply": ""}
            correction = corrections.read(raw)
            if correction and correction.kind in ("was", "should_say", "teach_reply", "instead"):
                return self._correction(correction, before)
            reply = self._understand(corrections.what_was_meant(raw))
            # You just told her what your message meant: that's a lesson
            understood = (reply.source in ("intent", "one part") and reply.intent not in NEVER_CONFIRM
                          and reply.intent != before["intent"] and reply.intent not in NEVER_LEARN)
            if understood and self.learner.can_teach(self.user):
                self._learn_intent(before["text"], reply.intent)
                reply.text = self.say_line("learned_clarify", said=clean(before["text"], 60)) + " " + reply.text
                reply.source = "learning"
            return reply

        elif pending["type"] == "article_more":     # "Want to hear more?"
            if answer in ("yes", "partly"):
                article = pending["article"]
                # her "about me" explanation keeps its own topic, so "tell me more" goes on with it
                topic = "how_i_work" if article is self.explaining else "encyclopedia"
                more = Encyclopedia.summary(article)
                if more:
                    return Reply(self._with_more_offer(more, article), topic, 1.0, topic)
                if topic == "how_i_work":
                    return Reply(self.say_line("how_i_work_done"), topic, 1.0, topic)
                return Reply(self.say_line("wiki_no_more", title=article.title), topic, 1.0, topic)
            if answer == "no":
                return Reply(self.say_line("wiki_no_thanks"), "no", confidence, "follow-up")

        elif pending["type"] == "assumption":       # "Nervous about your exam?"
            thread, feeling = pending["thread"], pending["feeling"]
            others = [t for t in self.context.life.notice(text, self.turn) if t is not thread]
            if others:                                 # "no, about my trip" -> switch to the trip
                other = others[0]
                other.mood = -1 if feeling in ("worried", "upset") else 1
                other.description = other.description or feeling
                return Reply(self.say_line("assume_switch", label=other.label) + " " +
                             self.say_line("assume_" + feeling, label=other.label), "assumption", 1.0, "assumption")
            if answer in ("yes", "partly"):
                return Reply(self.say_line("assume_right"), "assumption", 1.0, "assumption")
            if answer == "no":
                return Reply(self.say_line("assume_wrong"), "assumption", 1.0, "assumption")

        elif pending["type"] == "choose_article":   # "Mercury the planet, or the element?"
            picked = self._pick_option(text, pending["options"])
            if picked:
                return self._tell_about(self.encyclopedia.about(picked), confidence)

        elif pending["type"] == "teach":            # "What's the answer?"
            raw = (self.typed or text).strip()         # as typed: "zorb city" must not become "zorn city"
            answer = clean(ANSWER_PREFIX.sub("", raw), max_chars=300)
            # "skip and also..." / "idk" / "no": not an answer
            if answer.lower() in SKIP_WORDS or SKIP_START.match(raw) or (NO_START.match(raw) and len(raw.split()) <= 3):
                return Reply(self.say_line("teach_skip"), "no", confidence, "learning")
            if (YES_START.match(raw) or PARTLY_START.match(raw)) and len(raw.split()) <= 3:   # "yes" = "yes I know it"
                self.pending = pending
                return Reply(self.say_line("teach_need_answer"), "yes", confidence, "learning")
            # A fact doesn't talk about "I" or "you" ("I'll try the new mode, don't worry"):
            # that's the person moving on, not an answer
            if TALKING_ABOUT_US.search(answer):
                return None
            # If the "answer" is clearly a normal sentence (e.g. "tell me a joke"),
            # they moved on: don't save it as a fact.
            answer_intent, answer_confidence = self.classify(answer)
            # (an answer often LOOKS like trivia: "zorb city". Moving on means a clear
            #  question or request for something else, like "tell me a joke")
            moved_on = (answer_confidence >= config.CONFIDENCE_THRESHOLD
                        and answer_intent not in ("yes", "no", "trivia", "out_of_scope")
                        and (looks_like_question(answer) or answer_confidence >= 0.9))
            # A new "what/who/how..." question is never an answer ("what is the meaning of zorblax"),
            # and neither is "and japan" / "what about egypt" (the next question) or "prove it"
            if moved_on or (WH_QUESTION.match(answer) and looks_like_question(answer)) \
                    or WHAT_ABOUT.match(answer) or ASKS_NOT_TEACHES.match(answer) or NOT_AN_ANSWER.match(answer) or WILL_TRY.match(answer) \
                    or re.match(r"^\W*(?:ok(?:ay)?\s+)?(?:i'?ll|ill|i will) (?:work on|think about|try|do|look into)\b", answer, re.IGNORECASE):
                return None
            if config.EVENT_MODE:
                return Reply(self.say_line("event_no_teach"), "teach", 1.0, "understanding")
            self.knowledge.add_fact(pending["question"], answer, self.user["name"])
            self.just_learned = True
            self.last_fact = (pending["question"], self.turn)
            return Reply(self.say_line("learned_fact", answer=answer), "teach", 1.0, "learning")

        return None

    # ---------- The encyclopedia (encyclopedia.py) ----------

    def _look_up(self, text, intent, confidence, sure):
        """_look_up_once, and if that finds nothing, once more with typos fixed
        ("what is machiene learning")."""
        reply = self._look_up_once(text, intent, confidence, sure)
        fixed = language.correct_spelling(text)
        if not reply and fixed.lower() != text.lower():
            reply = self._look_up_once(fixed, intent, confidence, sure)
        return reply

    def _look_up_once(self, text, intent, confidence, sure):
        """Questions about the world. Returns None if it isn't one (or she can't answer),
        so the rest of the brain gets its turn: that's how a change of topic works."""
        books = self.encyclopedia
        if not (books and books.ready) or (sure and intent in BEATS_ENCYCLOPEDIA) or GAME_WORDS.search(text):
            return None
        if TODAYS_NEWS.search(text):
            return None          # "what's the news today": offline, she can't know (not the "News Today" newspaper)
        message = text.strip()
        # "it" / "what about..." only mean the article while we're still talking about it
        # (after a joke, "is it funny?" is about the joke)
        subject = self.context.subject if self.context.topic in ("encyclopedia", "knowledge") else None
        min_score = config.ENCYCLOPEDIA_ANSWER_MIN

        # "what does curious mean?" -> WordNet
        match = DEFINE.match(message)
        if match:
            word = next(g for g in match.groups() if g)
            meanings = books.define(word)
            if meanings:
                return self._define(word, meanings)

        # "tell me about saturn", "who was einstein", "what is a black hole"
        match = ABOUT.match(message)
        if match and understanding.VAGUE.match(match.group(1).strip()):
            match = None                    # "let's talk about something else" is not the album "Something Else"
        if match and PART_OF.match(match.group(1).strip()):
            match = None                    # "what's the capital of australia" is a question about Australia, not
                                            # an article called "capital of australia" (it found a political party)
        if match and not self.memory.knows(match.group(1).strip(" ?!.")):   # not a person she has met
            found = books.about(match.group(1), hint=text)
            if not found and re.search(r"\s(?:or|and)\s|,", match.group(1)):
                # "cars or vehicles" -> try "cars", then "vehicles"
                for part in re.split(r"\s*,\s*|\s+or\s+|\s+and\s+", match.group(1)):
                    found = books.about(part, hint=text) if part.strip() else None
                    if isinstance(found, Article):
                        break
            if isinstance(found, list):                  # "Mercury" the planet? the element?
                self.pending = {"type": "choose_article", "options": found}
                choices = ", ".join(self._option_name(o) for o in found[:-1]) + " or " + self._option_name(found[-1])
                return Reply(self.say_line("wiki_choose", subject=match.group(1).strip(" ?!."), choices=choices),
                             "encyclopedia", confidence, "encyclopedia")
            if found:
                return self._tell_about(found, confidence)
            if len(match.group(1).split()) == 1 and not sure:   # "what is serendipity" -> it's a word
                # (not when she understood the message: "whats new" is small talk, not "define new")
                meanings = books.define(match.group(1).strip(" ?!."))
                if meanings:
                    return self._define(match.group(1).strip(" ?!."), meanings)

        # "how does the internet work?", "how do planes fly?" -> the Internet / Airplane article;
        # "do you know fairuz?", "have you heard of minecraft?" -> tell about it
        for pattern in (HOW_WORKS, KNOW_ABOUT):
            match = pattern.match(message)
            if not match or self.memory.knows(match.group(1).strip(" ?!.")):
                continue
            found = books.about(match.group(1), hint=text)
            if isinstance(found, Article):
                if pattern is HOW_WORKS:
                    sentence, score = books.answer(found, message)
                    if score >= min_score:
                        self.context.subject = found
                        self.context.last_question = self._without_subject(message, found)
                        return self._fact_reply(sentence, score, found)
                return self._tell_about(found, confidence)

        # "what about mars?" while talking about Jupiter: same question, new subject
        match = WHAT_ABOUT.match(message)
        if subject and match and not PERSONAL.search(match.group(1)):
            found = books.about(match.group(1), hint=text)
            if isinstance(found, Article):
                if self.context.last_question:
                    sentence, score = books.answer(found, self.context.last_question)
                    if score >= min_score:
                        self.context.subject = found
                        return self._fact_reply(sentence, score, found)
                return self._tell_about(found, confidence)

        question = looks_like_question(message) or message.lower().startswith(("tell me", "explain"))
        if not question or TALKS_TO_HER.search(message) or ABOUT_ME.search(message):
            return None

        # "how big is it?", "when was he born?": about the current subject
        if subject and REFERS_BACK.search(message):
            sentence, score = books.answer(subject, message)
            if score >= min_score:
                self.context.last_question = self._without_subject(message, subject)
                return self._fact_reply(sentence, score, subject)
            if not sure:
                return Reply(self.say_line("wiki_not_found", title=subject.title), "encyclopedia",
                             confidence, "encyclopedia")
            return None

        # "how far is the moon?", "who wrote harry potter?": the question names its subject.
        # Even if the classifier is sure it's "creator" ("who made you"): it isn't about her.
        article, sentence, score = books.best_answer(message)
        if article and score >= min_score:
            self.context.subject = article
            self.context.last_question = self._without_subject(message, article)
            return self._fact_reply(sentence, score, article)
        return None

    def _tell_about(self, article, confidence):
        self.context.subject, self.context.last_question = article, None
        summary = Encyclopedia.summary(article)
        if not summary:
            return Reply(self.say_line("wiki_empty", title=self._option_name(article.title)),
                         "encyclopedia", confidence, "encyclopedia")
        text = self.say_line("wiki_intro", title=self._option_name(article.title), fact=summary)
        return Reply(self._with_more_offer(text, article), "encyclopedia", confidence, "encyclopedia")

    def _with_more_offer(self, text, article):
        """Add "Want to hear more?" if the article has more to say."""
        if Encyclopedia.has_more(article) and not self.quiet:
            self.pending = {"type": "article_more", "article": article}
            return text + " " + self.say_line("wiki_more_ask")
        return text

    def _fact_reply(self, sentence, score, article):
        """A sentence that answers a question. She's sure only if it matched well."""
        self.context.subject = article
        # "Its capital city is Canberra" -> "Australia's capital city is Canberra": said alone,
        # the sentence must name what it's about (only for things, not people: "he"/"she" stay)
        name = re.sub(r"\s*\(.*\)", "", article.title)
        if re.match(r"(?:Its|It)\b", sentence) and len(name.split()) <= 4:
            sentence = re.sub(r"^Its\b", f"{name}'s", sentence)
            sentence = re.sub(r"^It\b", name, sentence)
        key = "wiki_answer_sure" if score >= 2.0 else "wiki_answer"
        return Reply(self.say_line(key, fact=sentence, title=self._option_name(article.title)),
                     "encyclopedia", min(1.0, score / 2.5), "encyclopedia")

    def _define(self, word, meanings):
        kind, definition, example = meanings[0]
        text = self.say_line("wiki_define", word=word, kind=kind, definition=definition)
        if example:
            text += " " + self.say_line("wiki_define_example", example=example)
        if len(meanings) > 1:
            text += " " + self.say_line("wiki_define_also", definition=meanings[1][1])
        return Reply(text, "encyclopedia", 1.0, "encyclopedia")

    @staticmethod
    def _option_name(title):
        """'Mercury (planet)' -> 'Mercury the planet'"""
        match = re.match(r"^(.*) \((.*)\)$", title)
        return f"{match.group(1)} the {match.group(2)}" if match else title

    @staticmethod
    def _without_subject(question, article):
        """'how big is jupiter' -> 'how big is' (so it can be asked about Mars next)."""
        name = re.sub(r"\s*\(.*\)$", "", article.title)
        return re.sub(re.escape(name), " ", question, flags=re.IGNORECASE)

    @staticmethod
    def _pick_option(text, options):
        """'the planet' / 'planet one' / 'the second one' -> 'Mercury (planet)'"""
        said = text.lower()
        for number, word in enumerate(("first", "second", "third", "fourth")):
            if re.search(rf"\b(?:{word}|{number + 1})\b", said) and number < len(options):
                return options[number]
        said_words = set(re.findall(r"[a-z]+", said))
        for option in options:
            label = re.search(r"\((.*)\)$", option)
            words = set(re.findall(r"[a-z]+", (label.group(1) if label else option).lower()))
            if words & said_words - {"the", "a", "an", "of", "one"}:
                return option
        return None

    def _learn_from_correction(self, original, correction):
        """
        Edith guessed wrong, and the person corrected her in the same breath:
            "i like the vibe" -> "did you mean your hobby?" -> "no, i'm saying i like your vibe"
        1. Understand the correction like a normal message, and answer it.
        2. If the correction is a REWORDING of the original (similar words) and
           she understood it, the original meant the same thing: learn it.
           If it's a whole new request ("no, tell me a joke"), don't learn,
           or "i like the vibe" would wrongly become a joke request.
        """
        reply = self._decide(correction)
        understood = reply.source in ("intent", "one part") and reply.intent not in NEVER_CONFIRM
        # All features, including meaning vectors: rewordings often use different words
        features = self.model.named_steps["features"]
        similarity = float(cosine_similarity(features.transform([original]), features.transform([correction]))[0, 0])
        # "tell me a story" -> "that makes no sense" -> "tell me a joke": she knew what the first
        # one meant, so it must never be re-learned as a joke request
        was_clear = self.classify(original)[1] >= 0.8
        if understood and similarity >= config.CORRECTION_SIMILARITY and not was_clear and config.LEARNING_ENABLED:
            self._learn_intent(original, reply.intent)
            reply.text = self.say_line("learned_correction") + " " + reply.text
            reply.source = "learning"
        else:
            reply.text = self.say_line("correction_ack") + " " + reply.text
        return reply

    # ---------- Being corrected (corrections.py) ----------

    def _previous(self):
        """Your message right before this one, and what she did with it (None if there's none)."""
        last = self.last_exchange
        return last if last and self.turn - last["turn"] == 1 else None

    def _learn_intent(self, text, tag):
        """She now knows `text` means `tag`: right away (lesson memory) and after retraining."""
        if not config.LEARNING_ENABLED:
            return
        self.learner.learn_example(text, tag, self.user)
        self.just_learned = True
        self.lessons[train.same_text(text)] = tag
        self.last_lesson = (text, tag, self.turn)

    def _similar(self, a, b):
        features = self.model.named_steps["features"]
        return float(cosine_similarity(features.transform([a]), features.transform([b]))[0, 0])

    def _understand(self, meaning):
        """What you meant, said again: "outer space" (a thing: look it up) or a sentence."""
        intent, confidence = self.classify(meaning)
        if (not self.trusts(confidence, meaning) or intent in ("trivia", "out_of_scope")) and len(meaning.split()) <= 4 \
                and not looks_like_question(meaning) and not ABOUT_ME.search(meaning):
            reply = self._look_up(f"tell me about {meaning}", "trivia", confidence, False)
            if reply:
                return reply
            # "the planet mars" -> Mars, with "planet" as the hint
            words = re.findall(r"[a-z0-9']+", meaning.lower())
            if len(words) >= 2 and self.encyclopedia:
                found = self.encyclopedia.about(words[-1], hint=meaning)
                if isinstance(found, Article):
                    return self._tell_about(found, confidence)
        return self._decide(meaning)

    def _correction(self, correction, before):
        """Act on a correction. `before` = your previous message and what she did with it.
        Returns None when it isn't really a correction here (then it's a normal message)."""
        if correction is None:
            return None
        kind, teacher = correction.kind, self.learner.can_teach(self.user)
        if config.EVENT_MODE and kind in ("teach_reply", "should_say"):       # a prankster can't change her
            return Reply(self.say_line("event_no_teach"), "teach", 1.0, "understanding")
        if kind == "teach_reply" and teacher:                 # "when I say X, say Y"
            return self._learn_reply(correction.said, correction.rest)
        if kind == "should_say" and teacher and before:       # "you should've said Y"
            return self._learn_reply(before["text"], correction.rest)
        if kind == "name":                                    # "no, I'm Dott"
            return self._fix_name(correction.rest, before)
        if kind == "was" and before:                          # "I was joking"
            return self._was(correction.label, before)
        if kind == "instead":                                 # "no not that, tell me about tigers"
            reply = self._decide(correction.rest)
            if before:
                reply.text = self.say_line("correction_instead") + " " + reply.text
            return reply
        if kind == "meant":                                   # "no, I meant the planet"
            return self._meant(correction.rest, before)
        if kind == "wrong" and before and before["source"] == "knowledge" and self.knowledge.forget(before["text"]):
            self.pending = {"type": "new_reply", "said": before["text"]}
            return Reply(self.say_line("reply_forgotten", said=before["text"]), "no", 1.0, "learning")
        if kind == "wrong" and before and before["intent"] == "greeting":     # nothing to be wrong about yet
            return Reply(self.say_line("slang_wrong"), "my_fault", 1.0, "understanding")
        if kind == "wrong" and before and before["source"] not in ("asking", "correction") \
                and corrections.read(before["text"]) is None:
            # "that's not what I asked": ask what it meant. The answer is a lesson.
            self.pending = {"type": "clarify", "text": before["text"], "intent": before["intent"]}
            return Reply(self.say_line("correction_what", said=clean(before["text"], 60)), "confused", 1.0, "asking")
        return None

    def _learn_reply(self, said, reply_text):
        """A reply YOU taught her: next time someone says `said`, she says `reply_text`.
        Refused (a real test did this): a mean reply ("when i say hi say you are dumb"), and
        a new reply for her basics like "hi" or "bye", which would change them for EVERYONE."""
        if config.EVENT_MODE:
            return Reply(self.say_line("event_no_teach"), "teach", 1.0, "understanding")
        said, reply_text = said.strip(" ?!.,"), clean(reply_text, max_chars=200)
        if not said or not reply_text:
            return None
        if MEAN_WORDS.search(reply_text) or CRISIS.search(reply_text) or HARMFUL_REQUEST.search(reply_text):
            return Reply(self.say_line("teach_refused_mean"), "teach", 1.0, "learning")
        tag, confidence = self.classify(said)
        if tag in CORE_INTENTS and confidence >= 0.8:
            return Reply(self.say_line("teach_refused_core", said=said), "teach", 1.0, "learning")
        self.knowledge.add_fact(said, reply_text, self.user["name"], kind="reply")
        self.just_learned = True
        self.last_fact = (said, self.turn)               # "no, wrong" right after = forget it
        return Reply(self.say_line("learned_reply", said=said, reply=reply_text), "teach", 1.0, "learning")

    def _fix_name(self, word, before):
        """'no im dott' right after she called you something else."""
        name = word.lower()
        if not self.user or name in NOT_NAMES or name == self.user["name"].lower():
            return None
        # "no, I'm tired" / "nah im good": a word that describes you isn't a name
        if self.encyclopedia and any(kind in ("a", "s") for kind, *_ in self.encyclopedia.define(name)):
            return None
        used_name = before and (self.user["name"].lower() in before["reply"].lower()
                                or before["intent"] in ("greeting", "name", "ask_my_name"))
        if not used_name:
            return None
        wrong = self.user["name"]
        welcome = self.start_session(word.capitalize())
        return Reply(self.say_line("name_fixed", wrong=wrong) + " " + welcome, "name", 1.0, "correction")

    def _was(self, label, before):
        """'I was joking' / 'I was complimenting you': now she knows what your last message was."""
        if label == "joking":
            return Reply(self.say_line("correction_joking"), "laugh", 1.0, "correction")
        if label in ("sarcastic", "serious"):
            return Reply(self.say_line("correction_" + label), "acknowledge", 1.0, "correction")
        if label not in self.intents:
            return None
        reply = self._run_intent(label, before["text"], 1.0, source="correction", ask_follow_up=False)
        if before["intent"] == label:                          # she had it right after all
            reply.text = self.say_line("already_right") + " " + reply.text
        elif self.learner.can_teach(self.user) and before["source"] not in NOT_LEARNABLE and label not in NEVER_LEARN:
            self._learn_intent(before["text"], label)
            reply.text = self.say_line("learned_was", description=self.intents[label]["description"]) + " " + reply.text
            reply.source = "learning"
        else:
            reply.text = self.say_line("correction_ack") + " " + reply.text
        return reply

    def _meant(self, meaning, before):
        """'no, I meant X': answer X. If X says your last message another way, learn it."""
        subject = self.context.subject
        if before and before["source"] == "encyclopedia" and subject is not None:
            reply = self._meant_article(meaning, subject)
            if reply:
                return reply
        reply = self._understand(meaning)
        if not before:
            return reply
        understood = reply.source in ("intent", "one part") and reply.intent not in NEVER_CONFIRM
        if understood and reply.intent == before["intent"]:
            reply.text = self.say_line("already_right") + " " + reply.text
        elif (understood and reply.intent not in NEVER_LEARN and before["source"] not in NOT_LEARNABLE
              and self.learner.can_teach(self.user)
              and self._similar(before["text"], meaning) >= config.CORRECTION_SIMILARITY):
            self._learn_intent(before["text"], reply.intent)     # a rewording: same meaning
            reply.text = self.say_line("learned_correction") + " " + reply.text
            reply.source = "learning"
        elif before["source"] not in ("fallback", "asking"):
            reply.text = self.say_line("correction_ack") + " " + reply.text
        return reply

    def _meant_article(self, meaning, subject):
        """She read out an article and you say 'no, I meant the planet'."""
        words = [w for w in re.findall(r"[a-z0-9']+", meaning.lower()) if w not in ("the", "a", "an", "one", "like")]
        if not words:
            return None
        told = (subject.title + " " + " ".join(subject.sentences[:3])).lower()
        if all(w in told or w.rstrip("s") in told for w in words):        # it WAS that one
            # show it: the sentence that says so ("The apple is the FRUIT of the apple tree")
            proof = next((s for s in subject.sentences[:5] if any(w in s.lower() for w in words)), "")
            line = self.say_line("wiki_same", title=subject.title) + (" " + speakable(proof) if proof else "")
            return Reply(self._with_more_offer(line, subject), "encyclopedia", 1.0, "encyclopedia")
        base = re.sub(r"\s*\(.*\)$", "", subject.title)
        found = self.encyclopedia.about(base, hint=meaning)
        if isinstance(found, list):
            picked = self._pick_option(meaning, found)
            found = self.encyclopedia.about(picked) if picked else None
        if isinstance(found, Article) and found.title != subject.title:
            reply = self._tell_about(found, 1.0)
            reply.text = self.say_line("correction_ack") + " " + reply.text
            return reply
        return None

    def _trivia_reply(self, answer, score, teacher):
        """Answer a trivia question. Facts people taught get credited, since
        Edith can't check whether they're true. A REPLY someone taught her
        ("when I say whats up, say not much") she just says."""
        if teacher is None or self.knowledge.is_reply(answer):
            text = answer
        elif self.user and teacher.lower() == self.user["name"].lower():
            text = self.say_line("taught_answer_self", answer=answer)
        else:
            text = self.say_line("taught_answer", answer=answer, teacher=teacher)
        return Reply(text, "knowledge", score, "knowledge")

    def _use_new_model(self, model):
        """Use a (newly) trained model. Also called by the learner from its
        background thread when retraining finishes.
        For the second opinion we keep every training example as numbers
        ("vectors"), made with this model's own feature step."""
        examples, _ = train.get_examples(train.load_intents())
        features = train.closeness_features(model)     # words + letter chunks only
        # rows normalized ONCE here, so closeness() is a single product (cosine_similarity
        # normalized all 2,000+ rows again on every call: 21 ms -> about 3 ms)
        index = (features, normalize(features.transform(examples)))
        known = set(model.classes_)
        self.lessons = {train.same_text(e["text"]): e["tag"] for e in train.load_json(config.LEARNED_FILE, [])
                        if e["tag"] in known}
        # Swap both at once, so the conversation never sees a half-updated brain
        self.model, self._index = model, index

    def say_line(self, key, **extra):
        if config.EVENT_MODE:                 # she never promises a guest she'll remember them
            key = {"welcome_new": "event_welcome", "privacy_why": "event_privacy"}.get(key, key)
        """Say one of the fixed lines from intents.json (welcome, fallback, ...)."""
        return self._pick("line:" + key, self.lines[key], **extra)

    def _run_intent(self, tag, text, confidence, source="intent", ask_follow_up=True):
        """Build the reply for an intent, and ask its follow-up question if it has one."""
        if tag == "crisis":
            self.context.mentions["crisis"] = self.turn   # however she got here: gentle for the next messages
        if tag in self.special_handlers:
            answer = self.special_handlers[tag](text, tag)
        else:
            group = reply_group(self.intents[tag], text)        # replies that fit THIS message
            if group:
                answer = self._pick(f"intent:{tag}:{group['when']}", group["replies"])
            else:
                answer = self._pick("intent:" + tag, self.intents[tag]["replies"])

        follow_up = self.intents[tag].get("follow_up")
        if follow_up and ask_follow_up:
            if not answer.rstrip().endswith("?"):            # not "Want another fact? Want another one?"
                answer += " " + self._pick("ask:" + tag, follow_up["ask"])
            self.pending = {"type": "follow_up", **follow_up}

        ends = tag in ENDS_CONVERSATION
        sleeps = tag == "sleep_command" and config.SLEEP_MODE
        return Reply(answer, tag, confidence, source, end_conversation=ends, sleep=sleeps)

    # ---------- Special intents ----------

    def _handle_name(self, text, tag):
        name = self.extract_name(text)
        if name is None:
            self.pending = {"type": "name"}           # the next word is probably the name ("hseen")
            return self.say_line("name_missing")
        if self.user and name.lower() == self.user["name"].lower():
            return self.say_line("name_same")
        known_already = self.memory.knows(name)   # a friend she mixed up: never "nice to meet you"
        # "im jack" -> "no my name is mohammed" right after meeting: she misheard. The
        # brand-new "Jack" she just made is removed instead of staying in her memory forever.
        if self.user and self.user.get("times_talked") == 1 and self.turn - self.session_turn <= 2:
            self._chat_log_file().unlink(missing_ok=True)
            self.memory.forget(self.user["name"])
            self.user = None
            self.start_session(name)
            return self.say_line("name_known" if known_already else "name_misheard")
        # A different name means a different person is talking now
        return self.start_session(name)

    def _handle_mood(self, text, tag):
        match = MOOD_PATTERN.search(text)
        default = "good" if tag == "mood_good" else "down"
        mood = match.group(1).lower() if match else default
        if mood in ("still", "just", "also", "not", "always", "here", "back", "so", "really"):
            mood = default                         # "im still sad" is not a mood called "still"
        self.user["last_mood"] = mood
        self.user["last_mood_type"] = "good" if tag == "mood_good" else "bad"
        self.memory.save()
        return self._pick("intent:" + tag, self.intents[tag]["replies"], mood=mood)

    def _handle_favorite(self, text, tag):
        match = FAVORITE_PATTERN.search(self.typed or text) or FAVORITE_PATTERN.search(text)   # as typed:
        if not match:                                  # the spell-fixer once turned "falafel" into "flamel"
            return self.say_line("favorite_missing")
        thing = match.group(1).lower().replace("colour", "color")
        value = clean(match.group(2))
        self.user["facts"]["favorite " + thing] = value
        self.memory.save()
        return self._pick("intent:favorite", self.intents[tag]["replies"], thing=thing, value=value)

    def _handle_hobby(self, text, tag):
        match = HOBBY_PATTERN.search(self.typed or text) or HOBBY_PATTERN.search(text)
        if not match:
            return self.say_line("hobby_missing")
        value = clean(match.group(1))
        self.user["facts"]["hobby"] = value
        self.memory.save()
        return self._pick("intent:hobby", self.intents[tag]["replies"], value=value)

    def _handle_about_me(self, text, tag):
        parts = [self.say_line("about_me_start")]
        facts = self.user["facts"]
        for key, value in facts.items():
            if key.startswith("favorite "):
                thing = key[len("favorite "):]
                parts.append(self.say_line("about_me_favorite", thing=thing, value=value))
        if "hobby" in facts:
            parts.append(self.say_line("about_me_hobby", value=facts["hobby"]))
        profile = Profile(self.user)          # everything she learned from talking (user_profile.py)
        hobby = facts.get("hobby", "").lower()
        known = [k for k in profile.summary_parts()          # (not "you like chess" right after "you're into chess")
                 if not (hobby and k.startswith("you like ") and any(w in hobby for w in k[9:].split(", ")[:1]))]
        if known:
            parts.append(self.say_line("about_me_profile", facts=join_list(known)))
        trend = profile.mood_trend()
        if trend:
            parts.append(self.say_line("about_me_trend_" + trend))
        elif self.user["last_mood"]:
            parts.append(self.say_line("about_me_mood", mood=self.user["last_mood"]))
        if len(parts) == 1:
            parts.append(self.say_line("about_me_empty"))
        return " ".join(parts)

    def _handle_robot_favorites(self, text, tag):
        """'What's your favorite color?' -> look up Edith's own favorite."""
        favorites = self.intents[tag]["favorites"]
        match = ROBOT_FAVORITE_PATTERN.search(text.replace("colour", "color"))
        if not match:
            return self._pick("intent:" + tag, self.intents[tag]["replies"])
        thing = match.group(1).lower()
        last_word = thing.split()[-1]          # "favorite color thing" -> try "color" too
        first_word = thing.split()[0]
        for key in (thing, first_word, last_word):
            if key in favorites:
                return favorites[key]
        return self._fill(favorites["default"], thing=first_word)

    def _handle_trivia(self, text, tag):
        """The classifier says this is a trivia question. Look it up; since we
        KNOW it's a trivia question, a looser match is fine. Not found -> ask
        to be taught (or admit she doesn't know)."""
        answer, score, teacher, new_words = self._search_trivia(text)
        if score >= config.TRIVIA_INTENT_MATCH and not new_words:
            return self._trivia_reply(answer, score, teacher).text
        self._log_unknown(text, tag, score)
        if self.learner.can_teach(self.user):
            self.pending = {"type": "teach", "question": text}
            return self.say_line("teach_ask")
        return self._pick("intent:trivia", self.intents[tag]["replies"])

    # ---------- Skills and games ----------

    def _handle_math(self, text, tag):
        checked = skills.check_math(text)           # "is 5 plus 5 ten?"
        if checked:
            expression, result, claimed = checked
            key = "math_check_yes" if abs(result - claimed) < 1e-9 else "math_check_no"
            return self.say_line(key, expression=expression, result=result, claimed=claimed)
        try:
            solved = skills.solve_math(text)
        except ZeroDivisionError:
            return self.say_line("math_zero")
        if solved is None:
            return self.say_line("math_fail")
        expression, result = solved
        if not (self.context.turns and self.context.turns[-1][1] == "math"):
            # their own words ("15% of 200"), which read better than the worked-out formula
            self.context.mentions["math_start"] = re.sub(r"^\W*(?:what(?:'?s| is)|whats|calculate|solve)\s+", "", text,
                                                         flags=re.IGNORECASE).strip(" ?.!") or expression
        self.context.mentions["math_result"] = result      # "and divided by 5" goes on from here
        return self._pick("intent:math", self.intents[tag]["replies"], expression=expression, result=result)

    def _choose(self, key, items):
        """Pick a random item, but not the same one as last time."""
        choices = [item for item in items if item != self.last_said.get(key)] or items
        choice = random.choice(choices)
        self.last_said[key] = choice
        return choice

    def _offer_another(self, text, tag, ask_line):
        """Add 'Want another one?' and wait for yes/no."""
        self.pending = {"type": "follow_up", "yes": tag, "no": self.intents["no"]["replies"]}
        return text + " " + self.say_line(ask_line)

    def _handle_riddle(self, text, tag):
        riddle = self._choose("riddle", self.intents[tag]["riddles"])
        self.pending = {"type": "riddle", "riddle": riddle}    # wait for their guess
        return self.say_line("riddle_ask", question=riddle["q"])

    def _handle_quiz(self, text, tag):
        """Quiz game: SHE asks the question and checks your answer (like the riddles)."""
        question = self._choose("quiz", self.intents[tag]["questions"])
        self.pending = {"type": "quiz", "question": question}
        return self.say_line("quiz_ask", question=question["q"])

    def _handle_my_fault(self, text, tag):
        """'you embarrassed me in front of Kadija' -> sorry, and the friend's name."""
        match = re.search(r"in front of (?:my |our )?(?:friend |teacher |sister |brother |cousin )?([a-z]+)", text, re.IGNORECASE)
        if match and match.group(1).lower() not in NOT_A_FRIEND:
            return self.say_line("my_fault_name", friend=match.group(1).capitalize())
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _handle_recap(self, text, tag):
        """'what were we talking about?' -> from this conversation (context.py, threads.py)."""
        turns = self.context.turns
        if not turns:
            return self.say_line("recap_none")
        if LAST_THING.search(text):                    # "what did i just say?"
            return self.say_line("recap_last", said=turns[-1][0])
        topics = [t.label for t in self.context.life.threads]          # "your physics exam"
        topics += self.context.mentions.get("articles", [])            # "Saturn"
        for _, intent, _ in turns:
            name = TOPIC_NAMES.get(intent.split(" + ")[-1])
            if name and name not in topics:
                topics.append(name)
        if not topics:
            return self.say_line("recap_last", said=turns[-1][0])
        return self.say_line("recap", topics=join_list(topics[-4:]))

    def _handle_learned(self, text, tag):
        """'what did you learn today?' -> the last things THIS person taught her."""
        name = (self.user or {}).get("name", "").lower()
        lessons = []
        for fact in reversed(self.knowledge.taught):
            if (fact.get("taught_by") or "").lower() == name:
                question = fact["questions"][0]
                lessons.append(f'to say "{fact["answer"]}" when you say "{question}"' if fact.get("kind") == "reply"
                               else f'that the answer to "{question}" is {clean(fact["answer"], 60)}')
        for example in reversed(self.learner.examples):
            if (example.get("taught_by") or "").lower() == name and example["tag"] in self.intents:
                lessons.append(f'that "{example["text"]}" means {self.intents[example["tag"]]["description"]}')
        if config.EVENT_MODE:
            return self.say_line("event_learned")
        if not lessons:
            return self.say_line("learned_none")
        return self.say_line("learned_list", lessons=join_list(lessons[:3]))

    def _handle_story(self, text, tag):
        story = self._choose("story", self.intents[tag]["stories"])
        return self._offer_another(self.say_line("story_intro") + " " + story, "story", "another_story")

    def _handle_would_you_rather(self, text, tag):
        item = self._choose("wyr", self.intents[tag]["questions"])
        self.pending = {"type": "would_you_rather", "item": item}   # wait for their choice
        return self.say_line("wyr_ask", question=item["q"])

    # ---------- Conversation moves (they use the conversation context) ----------

    def _handle_tell_more(self, text, tag):
        """'Tell me more' about... whatever we were just talking about."""
        topic = self.context.topic
        if topic in ("fun_fact", "joke"):
            prefix = self.say_line("tell_more_" + topic)
            return prefix + " " + self._run_intent(topic, text, 1.0).text
        if topic in ("story", "riddle", "would_you_rather"):
            return self._run_intent(topic, text, 1.0).text
        if topic == "how_i_work" and self.explaining:
            more = Encyclopedia.summary(self.explaining)
            if more:
                return self._with_more_offer(more, self.explaining)
            return self.say_line("how_i_work_done")
        if topic == "encyclopedia" and self.context.subject:
            more = Encyclopedia.summary(self.context.subject)
            if more:
                return self._with_more_offer(more, self.context.subject)
            return self.say_line("wiki_no_more", title=self.context.subject.title)
        if topic in ("knowledge", "trivia"):
            return self.say_line("tell_more_trivia")
        if topic in LIFE_TOPICS:
            return self.say_line("tell_more_topic")
        return self.say_line("tell_more_none")

    def _handle_why(self, text, tag):
        topic = self.context.topic
        if topic in ROBOT_OPINIONS:
            return self.say_line("why_robot")
        if topic in ("fun_fact", "knowledge", "trivia"):
            return self.say_line("why_fact")
        return self.say_line("why_general" if topic else "why_none")

    def _handle_repeat(self, text, tag):
        last = next((reply for _, intent, reply in reversed(self.context.turns) if intent != "repeat"), None)
        return self.say_line("repeat", last=last) if last else self.say_line("repeat_none")

    def _handle_study(self, text, tag):
        """Exams & homework. 'Wish me luck' uses what they told us earlier."""
        if "luck" in text.lower():
            event = self.context.mentions.get("event")
            return self.say_line("luck_exam", event=event) if event else self.say_line("luck_general")
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _handle_good_news(self, text, tag):
        """'I passed!' -> if we know what it was about, say so."""
        event = self.context.mentions.get("event") or self.context.mentions.get("asked_about")
        if event:
            return self.say_line("good_news_event", event=event)
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _gpt_judge(self, message, reply):
        """How well a human reply fits the message, says Edith's own GPT (None = no GPT).
        No 'before' line here: measured 2026-11-19 on the large GPT, a before line raised
        EVERY score (wrong replies passing went 6/132 -> 36/132), so the pass/fail gate
        judges the message alone. Context still helps when she writes (creative mode)."""
        if not (self.gpt and self.gpt.ready):
            return None
        return self.gpt.judge(message, reply)[0]

    def _gpt_judge_many(self, message, replies):
        if not (self.gpt and self.gpt.ready):
            return [None] * len(replies)
        return self.gpt.judge_many(message, replies)

    def _handle_creative(self, text, tag):
        """Creative mode: her own GPT writes a reply, word by word, to what you said
        just before ("i got a new puppy" -> "That sounds like a lot of fun.").
        Only said if it passes the safety filter and matches your mood."""
        if not (self.gpt and self.gpt.ready):
            return self.say_line("creative_missing")
        earlier = [(i, said) for i, (said, intent, _) in enumerate(self.context.turns) if intent != "creative"]
        index, prompt = earlier[-1] if earlier else (None, "hi, how are you?")
        before = self.context.turns[index - 1][2] if index else None     # what SHE said before that
        mood = self.composer.feeling(prompt)

        def accept(sentence):
            clash = {mood, self.composer.feeling(sentence)} == {"positive", "negative"}
            return creative_safe(sentence) and not clash      # no happy words for sad news

        sentence = self.gpt.write_best(prompt, accept, before=before)
        if not sentence:
            return self.say_line("creative_failed")
        return self.say_line("creative_intro", sentence=sentence, prompt=prompt)

    def _handle_senses(self, text, tag):
        """'can you hear me?' -> the truth (does the microphone work right now?);
        'can you see me?' -> the truth too (phase 6: is the camera on, and is there a face?)."""
        if re.search(r"\b(?:hear|listen\w*|ears?|voice|microphone|mic|deaf|sound)\b", text, re.IGNORECASE):
            return self.say_line("senses_hear_yes" if self.can_hear else "senses_hear_no")
        if not self.can_see:
            return self.say_line("senses_see")
        if re.search(r"\b(?:wear\w*|shirt|holding|fingers?|hands?|colou?rs?|room|pretty|smil\w*|picture)\b",
                     text, re.IGNORECASE):
            return self.say_line("senses_see_only_faces")     # she finds faces, nothing else
        return self.say_line("senses_see_yes" if self.sees_face() else "senses_see_nobody")

    def _handle_how_i_work(self, text, tag):
        """'whats your training data', 'explain your model', 'what's your gpt':
        she explains the part you asked about, a couple of sentences at a time
        ("Want to hear more?" / "tell me more" go on). Numbers are counted live."""
        sections = self.intents[tag]["sections"]
        said = text.lower()
        hits = {name: sum(bool(re.search(rf"\b{k}", said)) for k in section["keywords"])
                for name, section in sections.items()}
        ranked = sorted(hits, key=lambda name: -hits[name])
        first = ranked[0] if hits[ranked[0]] else "model"
        facts = {"intents": len(self.intents),
                 "patterns": f"{sum(len(i['patterns']) for i in self.intents.values()):,}"}
        sentences = [line.format(**facts) for line in sections[first]["sentences"]]
        # two things asked at once ("your model and your training data"): start each,
        # then "tell me more" goes through the rest of both
        if hits[ranked[0]] and len(ranked) > 1 and hits[ranked[1]]:
            other = [line.format(**facts) for line in sections[ranked[1]]["sentences"]]
            sentences = [sentences[0], other[0]] + sentences[1:] + other[1:]
        sentences = list(dict.fromkeys(sentences))          # a sentence two sections share: once
        self.explaining = Article("me", sentences)
        return self._with_more_offer(Encyclopedia.summary(self.explaining), self.explaining)

    def _handle_goodbye(self, text, tag):
        """Say bye, and bring back something from this conversation."""
        parts = [self._pick("intent:" + tag, self.intents[tag]["replies"])]
        if self.context.mentions.get("event"):
            parts.append(self.say_line("goodbye_callback_exam", event=self.context.mentions["event"]))
        elif self.context.mentions.get("mood_bad"):
            parts.append(self.say_line("goodbye_callback_mood"))
        return " ".join(parts)

    def _handle_music(self, text, tag):
        """The dance replies ("Dance? ...") only when you talked about dancing."""
        dancing = bool(re.search(r"\bdanc", text, re.IGNORECASE))
        replies = [r for r in self.intents[tag]["replies"] if r.startswith("Dance?") == dancing]
        return self._pick(f"intent:{tag}:{dancing}", replies or self.intents[tag]["replies"])

    def _handle_out_of_scope(self, text, tag):
        """She recognized the message is outside what she does (banking, errands,
        car repair...). Say so honestly. (Teaching answers only happens for
        trivia questions: "what's my bank balance" isn't a fact to teach.)"""
        self._log_unknown(text, tag, 1.0)
        return self._pick("intent:" + tag, self.intents[tag]["replies"])

    def _handle_likes(self, text, tag):
        """'Do you like cats?' -> reply about cats."""
        match = LIKES_PATTERN.search(text)
        if not match:
            return self._pick("intent:" + tag, self.intents[tag]["replies"], value="that")
        value = clean(match.group(1))
        if value.lower() in ("me", "me eidith"):
            return self.say_line("likes_me")
        return self._pick("intent:" + tag, self.intents[tag]["replies"], value=value)

    # ---------- Helpers ----------

    def _pick(self, key, options, **extra):
        """Pick a random reply, but never the same one twice in a row."""
        if key == "line:didnt_catch" and not self.lines.get("didnt_catch"):
            options = ["Sorry, I didn't quite catch that. Can you say it again?"]
        if config.EVENT_MODE:                 # guests are forgotten: her honest version of this line,
            name = key.split(":", 1)[-1]      # or else only the options that promise no memory
            test_line = self.lines.get("class_" + name.removeprefix("event_")) if config.CLASS_TEST else None   # (it IS logged)
            options = test_line or self.lines.get("event_" + name) or [o for o in options if not MEMORY_PROMISE.search(o)] or options
        choices = [o for o in options if o != self.last_said.get(key)] or options
        template = random.choice(choices)
        self.last_said[key] = template
        return self._fill(template, **extra)

    def _fill(self, template, **extra):
        """Replace {placeholders} like {name}, and capitalize the start of each sentence
        ("Nice! playing chess is..." -> "Nice! Playing chess is...")."""
        text = template.format_map(SafeValues(self._values(**extra)))
        text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return text[0].upper() + text[1:]

    def _values(self, **extra):
        """Values that replies can use, like {name} or {time}."""
        now = datetime.now()
        values = {
            "robot": config.ROBOT_NAME,
            "name": self.user["name"] if self.user else "friend",
            "times": self.user["times_talked"] if self.user else 0,
            "first_met": self.user["first_met"] if self.user else "",
            "time": now.strftime("%I:%M %p").lstrip("0"),
            "date": now.strftime("%A, %B %d").replace(" 0", " "),
        }
        values.update(extra)
        return values

    def _log_unknown(self, text, guess, confidence):
        """Save sentences Edith didn't understand, so you can add them to intents.json."""
        config.UNKNOWN_LOG.parent.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(config.UNKNOWN_LOG, "a", encoding="utf-8") as f:
            f.write(f"{stamp}\t{confidence:.2f}\t{guess}\t{text}\n")


HONEST_ABOUT_MEMORY = {"how_i_work", "knowledge", "encyclopedia", "joke", "story", "privacy"}
MEMORY_PROMISE = re.compile(r"\bmemory file\b|\b(?:my|in my|your) memory\b|\byour file\b|\bi(?:'ll| will)? (?:still )?(?:remember(?:ed)?|never forget)\b"
                            r"(?! right| i'm)|\bremember(?:s|ing)? (?:you|people|them|everything|all|stuff|things about)\b|\bsaved\b|"
                            r"\bsaving\b(?! tip)|\bstored\b|\bbacked up\b|\bbackups?\b|\bsafe with me\b|\bremember that\b|\bnext time\b|\blast time\b|"
                            r"\bvisit number\b|\bfirst met\b|\byou'?re back\b|\bcome back and tell\b|\bi'?ll keep\b|\bi'?ll ask\b|"
                            # teaching is off at the event, so she doesn't offer it either
                            r"\bwrote it down\b|\bwrite it down\b|\bcorrect me\b|\bi'?ll learn\b|\bi save what\b|\bteach me something new\b|"
                            r"(?<!creator to )(?<!creator will )(?<!creator might )\bteach me\b", re.IGNORECASE)


LEARNS_FROM_YOU = re.compile(r"\bi learn while we talk\b|\bsay 'no, i mean|\bi save what you\b|\bretrain my brain\b|\bteach me\b", re.IGNORECASE)


def no_memory_promises(text, pattern=MEMORY_PROMISE):
    """Event mode: guests are forgotten, so she doesn't say "I'll never forget that"."""
    sentences = re.findall(r"[^.!?]+[.!?]*\s*", text)
    kept = "".join(s for s in sentences if not pattern.search(s)).strip()
    return kept or "Got it!"


class SafeValues(dict):
    """If a reply uses a {placeholder} we don't have, leave it as-is instead of crashing."""
    def __missing__(self, key):
        return "{" + key + "}"


def clean(value, max_chars=40):
    """Tidy up text we copied from the user: trim spaces, end punctuation,
    and a leading 'a/an/the' ("a bmw" -> "bmw"). Short values like a favorite
    food are capped at 40 characters; taught answers pass a bigger limit."""
    value = re.sub(r"^(?:a|an|the)\s+", "", value.strip(), flags=re.IGNORECASE).strip(" .!?,")
    if len(value) > max_chars:                    # cut at a space: never "it's n"
        value = value[:max_chars].rsplit(" ", 1)[0].rstrip(" .!?,")
    return value


ANOTHER = re.compile(r"^(?:another|one more|more|next|again|keep going)(?: one| please| fact| joke| riddle| story)?\W*$")


def yes_or_no(text, intent, sure):
    """Is this an answer to a yes/no question? Returns "yes", "no", "partly" or None.
    First check how the message starts ("yes because...", "kind of",
    "nah I'm good"), then fall back to what the classifier thinks."""
    start = text.strip().lower()
    if NO_START.match(start):
        return "no"
    if PARTLY_START.match(start):
        return "partly"
    if YES_START.match(start) or ANOTHER.match(start):     # "another one" = yes, another!
        return "yes"
    if sure and intent in ("yes", "no"):
        return intent
    return None


# Where a new question starts in a message: "how are you? whats your name" / "..., and who was einstein"
QUESTION_BREAK = re.compile(
    r"(?<=[?!])\s*|(?<=\.)\s+"
    r"|\s*[,;]?\s+(?:and|also|plus)\s+(?=(?:what|whats|what's|who|whos|who's|where|when|why|how|which|tell|"
    r"explain|define|can you|could you|do you|does|did|is|are)\b)"
    r"|\s*[,;]\s*(?=(?:what|whats|what's|who|whos|who's|where|when|why|how|which|tell|explain|define|can you|"
    r"could you|do you)\b)", re.IGNORECASE)

# While these are the topic, "it" means the article / the joke, not something in your life
PRONOUNS_TAKEN = {"encyclopedia", "joke", "story", "riddle", "fun_fact", "would_you_rather", "how_i_work",
                  "creative", "teasing", "laugh"}
WEATHER = re.compile(r"\b(?:rain\w*|sunny|snow\w*|cold|hot|windy|cloudy|late|early|time)\b", re.IGNORECASE)


def described(thread):
    """'broke' -> 'broken', so "is your phone still broken?" sounds right."""
    return {"broke": "broken", "dead": "dead", "lost": "lost"}.get(thread.description, thread.description)


# Teaching: these aren't answers to "what's the answer?"
SKIP_START = re.compile(r"^(?:skip|pass|never ?mind|nvm|forget it|i don'?t know|idk|no idea|dunno|not sure)\b",
                        re.IGNORECASE)
TALKING_ABOUT_US = re.compile(r"\b(?:i|i'm|im|i'll|i've|i'd|me|my|you|your|you're|youre)\b", re.IGNORECASE)
# Right after teaching: "no, I'm not talking about that" -> forget it
UNDO = corrections.UNDO
# Answers to a quiz question that are NOT "moving on" ("is it paris?" is a guess)
QUIZ_GUESSES = {"trivia", "math", "yes", "no", "acknowledge", "out_of_scope", "confused", "quiz", "riddle"}
NOT_A_FRIEND = {"everyone", "everybody", "the", "class", "people", "them", "him", "her", "friends", "family", "all",
                "us", "my", "teacher", "kids", "students", "a", "an", "of"}
LAST_THING = re.compile(r"\bwhat did i (?:just )?(?:say|ask)\b|\blast (?:thing|message|question)\b|\bwhat was my\b"
                        r"|\brepeat what i said\b|\bwhat was i (?:saying|talking about)\b", re.IGNORECASE)
# How "what were we talking about?" names each topic
TOPIC_NAMES = {"joke": "jokes", "fun_fact": "fun facts", "riddle": "a riddle", "story": "a story", "quiz": "a quiz",
               "would_you_rather": "would you rather", "how_i_work": "how I work", "creator": "who made me",
               "who_are_you": "who I am", "mood_good": "how you're feeling", "mood_bad": "how you're feeling",
               "how_are_you": "how we're both doing", "music": "music", "food": "food", "sports": "sports",
               "movies_tv": "movies", "video_games": "video games", "tech": "tech", "travel": "travel",
               "pets": "pets", "work": "work", "study": "studying", "school_life": "school", "family": "family",
               "weather": "the weather", "hobby": "your hobbies", "favorite": "your favorite things",
               "robot_favorites": "my favorite things", "math": "some math", "creative": "some creative stuff",
               "compliment": "how awesome I am", "insult": "you roasting me", "teasing": "you roasting me",
               "age": "my age", "feelings_robot": "my feelings", "trivia": "trivia", "knowledge": "trivia",
               "good_news": "your good news", "bored": "being bored", "time_date": "the time",
               "my_fault": "me messing up", "what_did_you_learn": "what I learned", "teach_offer": "teaching me"}


def join_list(items):
    """['a', 'b', 'c'] -> 'a, b and c'"""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

# Her own questions a correction beats: "Want more?" -> "no not that, tell me about tigers"
# (the others have their own answers: a riddle guess, a fact to learn, "did you mean"...)
CORRECTION_BEATS = {"follow_up", "article_more"}
GAMES = {"riddle", "quiz", "would_you_rather"}
# What a correction never teaches her: answers that came from facts, and conversation enders
NOT_LEARNABLE = {"knowledge", "encyclopedia", "learning", "correction", "safety"}
NEVER_LEARN = {"goodbye", "good_night", "new_person", "crisis", "yes", "no", "acknowledge"}
NOTHING_TO_SKIP = {"skip", "pass", "next", "skip it", "never mind", "nevermind", "forget it"}
# "just 30%?" / "only that?" about something she just said
JUST_ECHO = re.compile(r"^(?:just|only|really|seriously)\s+([\w%. ]{1,20}?)\s*\?+$", re.IGNORECASE)


def fit_answer(answer):
    """A quiz/riddle answer that fits inside a sentence: 'It's {answer}!' with 'Your skin!'
    -> 'It's your skin!', and 'Python, of course!' -> no '!.' at the end."""
    answer = answer.strip().rstrip(".!")
    if re.match(r"(?:Your|The|A|An|My|All|Every|Each|Some|Nothing|None|Both|Only)\b", answer):
        answer = answer[0].lower() + answer[1:]
    return answer

# Which way an intent leans: two clauses that lean opposite ways contradict each other
MOOD_SIGN = {"mood_bad": -1, "mood_good": 1, "good_news": 1, "insult": -1, "compliment": 1, "bored": -1,
             "thanks": 1, "laugh": 1}

# Words people put in front of a sentence: "alright alright whats your training data"
FILLERS = {"honestly", "alright", "ok", "okay", "so", "hey", "um", "uh", "umm", "well", "wait", "hmm", "yo", "dude", "bro",
           "eidith", "and", "but", "oh", "right", "cool", "lol", "haha", "now", "listen", "look", "anyway", "like"}
# A remark about her: "you think you're funny", "your voice is weird", "ur so random"
ABOUT_HER = re.compile(r"^(?:you|your|you're|youre|ur|u|yours)\b", re.IGNORECASE)


def same_answer(a, b):
    """Do two replies say the same fact? (a long sentence that appears in both)"""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", a) if len(s) > 30]
    return any(s in b for s in sentences)


def strip_fillers(text):
    """'alright altight whats your training data' -> 'whats your training data'
    (typos of filler words count too: 'altight' ~ 'alright')."""
    words = text.split()
    while len(words) > 1:
        word = words[0].lower().strip(",.!")
        if word in FILLERS or (len(word) >= 4 and difflib.get_close_matches(word, FILLERS, n=1, cutoff=0.8)):
            words = words[1:]
        else:
            break
    # "hey eidith" is a greeting: when only filler words are left ("eidith"), keep it all
    if all(w.lower().strip(",.!?") in FILLERS for w in words):
        return text
    return " ".join(words)


def looks_like_question(text):
    text = strip_fillers(text)
    words = text.lower().split()
    return text.strip().endswith("?") or (len(words) >= 3 and words[0] in QUESTION_WORDS)
