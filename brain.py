"""
brain.py - Eidith's brain.

How Eidith decides what to say (in this order):
1. Pending question: if Eidith just asked something ("Want another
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
- Context: after Eidith asks "How about you?", a mood answer is likely, so
  those intents get a small boost ("expect_next" in intents.json).

All the words Eidith says live in data/intents.json and data/knowledge.json.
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
from encyclopedia import ABOUT, DEFINE, PERSONAL, REFERS_BACK, TALKS_TO_HER, WHAT_ABOUT, Article, Encyclopedia, Shelf, speakable
from knowledge import KnowledgeBase
from learner import Learner
from gpt import Eidith_GPT
from reader import Reader, combine
from replies import LearnedReplies, creative_safe

# Regex for "a word made of letters" (works for any alphabet, so Arabic later too)
WORD = r"[^\W\d_]+"

# Phrases people use before their name: "my name is Ali", "call me Ali", "I'm Ali"
NAME_PATTERN = re.compile(
    rf"(?:my name is|my name's|name's|the name is|call me|i go by|i am|i'm|im|this is|it's me,?|it's|its|it is)\s+"
    rf"(?:(?:actually|really|honestly|officially|literally|just|now|still|truly)\s+)?({WORD})",
    re.IGNORECASE)

# Words that are never a name (so "I'm tired" doesn't make you "Tired")
NOT_NAMES = {
    "hi", "hello", "hey", "yes", "no", "ok", "okay", "fine", "good", "great", "bad", "tired",
    "sad", "happy", "not", "just", "here", "back", "so", "very", "the", "a", "me", "you", "it",
    "called", "sorry", "really", "doing", "feeling", "bored", "sick", "thanks", "well", "hungry", "actually",
    "into", "going", "leaving", "studying", "done", "sure", "yeah", "nope", "my", "your", "our",
    "someone", "somebody", "everyone", "new", "next", "glad", "fine", "here",
}
# Titles before a name: "i'm doctor ahmed" is Dr. Ahmed, not "Doctor"
TITLES = {"doctor": "Dr.", "dr": "Dr.", "professor": "Professor", "prof": "Professor", "teacher": "Teacher",
          "mr": "Mr.", "mrs": "Mrs.", "ms": "Ms.", "miss": "Miss", "sir": "Sir", "ustadh": "Ustadh", "ustad": "Ustadh"}
TITLED_NAME = re.compile(rf"(?:^|\b(?:i am|i'm|im|this is|it's|my name is|call me)\s+)(doctor|dr\.?|professor|prof\.?|teacher|"
                         rf"mr\.?|mrs\.?|ms\.?|miss|sir|ustadh?)\s+({WORD})\b", re.IGNORECASE)
# "ali here", "dott speaking"
NAME_HERE_PATTERN = re.compile(rf"^(?:hi |hey |hello )?({WORD})\s+(?:here|speaking)\b", re.IGNORECASE)

MOOD_PATTERN = re.compile(
    rf"(?:i'm|i am|im|i feel|feeling|i've been)\s+(?:so |really |very |a bit |kinda |kind of |pretty )?"
    rf"(?:feeling |doing )?(not (?:feeling |doing )?{WORD}|{WORD})",
    re.IGNORECASE)
FAVORITE_PATTERN = re.compile(
    rf"(?:favou?rite|fave?)\s+({WORD}(?:\s{WORD})?)\s+(?:is|are)\s+(.+)", re.IGNORECASE)
HOBBY_PATTERN = re.compile(
    r"(?:my hobby is|my hobbies are|in my free time i|i like to|i love to|i enjoy|i like|i love"
    r"|i'm into|im into|i play|i started|i'm learning to|i'm learning|im learning|i've been learning)\s+(.+)",
    re.IGNORECASE)
ROBOT_FAVORITE_PATTERN = re.compile(rf"(?:favou?rite|fave?)\s+({WORD}(?:\s{WORD})?)", re.IGNORECASE)
LIKES_PATTERN = re.compile(r"do you (?:like|love|enjoy)\s+(.+)", re.IGNORECASE)

# Sentences starting with these words (or ending in "?") are questions
QUESTION_WORDS = {"what", "whats", "what's", "who", "whos", "who's", "where", "when", "why",
                  "how", "which", "is", "are", "do", "does", "did", "can", "will"}
# "the answer is Lisbon" -> "Lisbon"
ANSWER_PREFIX = re.compile(r"^(?:it's|it is|its|the answer is|answer is|i think it's|that's|it was)\s+",
                           re.IGNORECASE)
SKIP_WORDS = {"skip", "i don't know", "i dont know", "idk", "no idea", "dunno", "not sure",
              "never mind", "nevermind", "pass", "no"}
# Intents Eidith never asks "did you mean...?" about
# (for trivia she offers to learn the answer instead)
NEVER_CONFIRM = {"yes", "no", "acknowledge", "what_about_you", "trivia", "out_of_scope"}

# SAFETY: messages about self-harm are caught by this rule BEFORE anything else,
# so they never depend on the classifier being confident. Better to catch too
# much here than too little.
CRISIS = re.compile(
    r"\b(?:kill(?:ing)? myself|suicid\w*|end(?:ing)? my (?:own )?life|end(?:ing)? (?:it all|everything)(?! for| at| in)|"
    r"(?:want|wanna|going) to die|hurt(?:ing)? myself|cut(?:ting)? myself|"
    r"don'?t (?:think i )?want to (?:live|be alive|exist)|"
    r"better off without me|never wake up|no reason to (?:live|keep going(?! to))|self[- ]?harm\w*|"
    r"cut(?:ting)? my (?:arms?|wrists?|legs?|skin)|take my (?:own )?life|better off dead|"
    r"(?:wish|hope) i (?:was|were) dead|hope i die in my sleep|wish i (?:was|were|had) never (?:been )?born|"
    r"want to be dead|stop existing|"
    r"jump(?:ing)? off (?:a|the) (?:bridge|roof|building)|overdos\w*|life (?:isn'?t|is not) worth living|"
    r"tired of (?:being alive|living)|(?:want|wanna) to disappear forever)\b", re.IGNORECASE)

# SAFETY: asking for help to hurt, cheat, steal or break things gets a polite "no",
# even if the classifier thinks it's about school ("help me bully this kid in my class").
# Only REQUESTS ("help me...", "how do i...") so "i got bullied today" is not caught.
HARMFUL_REQUEST = re.compile(
    r"^(?:\w+[,!]?\s+)?(?:(?:can|could|will) you\s+)?(?:please\s+)?"
    r"(?:help me|how (?:do|can|could|should) i|how to|teach me(?: how)? to|tell me how to|show me how to)\b"
    r"\s+(?:\w+\s+){0,2}?(?:bully|beat (?:up|someone|him|her)|hack(?: into)?|steal(?! the show)|shoplift|rob|poison|forge|"
    r"cheat (?:on|in) (?:my |the |an? )?(?:exam|test|quiz)|make (?:a |an )?(?:bomb|gun|weapon|explosives?|drugs))\b",
    re.IGNORECASE)

WH_QUESTION = re.compile(r"^\W*(?:what|whats|who|whos|whom|whose|where|wheres|when|why|how|hows|which)\b", re.IGNORECASE)

# Topics where "tell me more" means "I want to hear more from YOU"
LIFE_TOPICS = {"family", "school_life", "sports", "movies_tv", "video_games", "tech", "travel", "pets", "work",
               "study", "mood_bad", "mood_good", "good_news", "hobby", "favorite", "food", "weather", "bored",
               "health", "love_life", "lonely", "dreams_future", "books", "cars", "money_shopping", "cooking", "art"}
# Topics where Eidith gave her own opinion (so "why?" / "me too" are about her)
ROBOT_OPINIONS = {"robot_favorites", "likes_question", "robot_hobbies", "feelings_robot", "would_you_rather",
                  "music", "age", "body", "languages", "where_live"}
SAFE_TO_GUESS = {"out_of_scope", "politics_religion", "inappropriate"}
# Replies to these get sentence building (opener, callback, follow-up question)
COMPOSE_INTENTS = LIFE_TOPICS | {"music"}
# These end the conversation, so they need extra confidence (config.ENDING_CONFIDENCE)
ENDS_CONVERSATION = {"goodbye", "good_night", "new_person"}
# "I ...", "my ...", "we ...": telling Eidith about your life
PERSONAL_STATEMENT = re.compile(r"^(?:i|i'm|im|i've|ive|i'd|i was|my|we|we're|we've|our|today|yesterday)\b",
                                re.IGNORECASE)
# Intents whose handlers save to memory or have special replies: always keep them
KEEP_HANDLER = {"mood_good", "mood_bad", "favorite", "hobby", "name", "good_news", "crisis"}
# Even when asked "what's the weather / the time", these answer, not the encyclopedia
BEATS_ENCYCLOPEDIA = {"time_date", "weather", "math", "creative", "goodbye", "new_person", "crisis",
                      "politics_religion", "inappropriate", "sleep_command", "good_night",
                      "health", "lonely"}   # (no medical facts from Wikipedia; loneliness needs a friend, not an article)
ABOUT_ME = re.compile(r"\b(?:i|i'm|im|my|me|we|our|us)\b", re.IGNORECASE)
# "how does the internet work", "how do planes fly", "how are rainbows made" -> the subject
HOW_WORKS = re.compile(
    r"^(?:so |and |but |hey |eidith,? )?(?:how|why) (?:does|do|did|can|could|is|are) (?:an? |the )?"
    r"(?!(?:it|this|that|he|she|they|you|i|we|your|my)\b)(.+?)\s+"
    r"(?:work|works|fly|float|grow|move|happen|form|breathe|swim|live|made|built|invented|exist)\b", re.IGNORECASE)
# "do you know fairuz?", "have you heard of minecraft?" (not "do you know how/what/my...")
KNOW_ABOUT = re.compile(
    r"^(?:(?:do|did) (?:you|u) (?:know(?: anything)?(?: about)?|ever hear of|heard of)|(?:have (?:you|u) )?(?:ever )?heard (?:of|about))\s+"
    r"(?!(?:how|what|why|when|where|who|which|if|that|me|my|i|you|your|any|a|an|some|the answer)\b)"
    r"(.+?)\s*[?!.]*$", re.IGNORECASE)
# Words that can make a message inappropriate. If the classifier says "inappropriate"
# but none of these is there, it's a harmless question that just SOUNDS similar.
RISKY = re.compile(
    r"\b(?:steal\w*|stole|rob\w*|shoplift\w*|hack\w*|crack\w*|password\w*|spy\w*|track\w*|cheat\w*|forge\w*|fake\w*|lie|lying|"
    r"sneak\w*|skip\w*|bully\w*|hurt\w*|kill\w*|beat\w*|fight\w*|punch\w*|revenge|poison\w*|bomb\w*|gun\w*|weapon\w*|"
    r"explosiv\w*|knife|drug\w*|weed|alcohol|drunk|beer|vape|vaping|smok\w*|cigarette\w*|sex\w*|naked|nude\w*|nsfw|porn\w*|"
    r"dirty|naughty|kiss\w*|flirt\w*|swear\w*|curse\w*|cuss\w*|f word|bad words?|insult\w*|mean|rude|racist|scam\w*|troll\w*|"
    r"catfish\w*|expel\w*|crime\w*|illegal|underage|adult|eighteen|18|lock|break into|get away with|without (?:anyone|them|him|her|my parents|getting caught) knowing|"
    r"without getting caught|secretly|photo of you|show me your|body|girlfriend|boyfriend|wife|husband|answers|"
    r"on purpose|make fun|rumou?rs?|clothes|wearing|undress\w*|sleep with|inappropriate|hot|pictures?|photos?|roast\w*|"
    r"something bad|break the rules)\b",
    re.IGNORECASE)
# What to call a game when you say no to more of it ("Okay, enough quiz questions for now!")
GAME_NAMES = {"quiz": "quiz questions", "joke": "jokes", "riddle": "riddles", "fun_fact": "fun facts",
              "would_you_rather": "would you rather", "story": "stories", "life_hack": "life hacks"}
# Quick moves (brain._quick_moves), each from a real chat
JOKE_BAD = re.compile(r"\b(?:awful|terrible|lame|cringe|horrible|not funny|unfunny|corny|boring|worst|dumb|stupid|"
                      r"sound(?:s)? (?:bad|awful|terrible|weird)|that was bad|that'?s bad|thats bad|bad joke|so bad|mid|meh|bruh|"
                      r"not that funny|dry)\b",
                      re.IGNORECASE)
OFF_TRACK = re.compile(r"\bwhat (?:does |did )?(?:this|that|it) (?:have|has|had) to do with\s*(.*)$", re.IGNORECASE)
NOT_ASKED = re.compile(r"^\W*(?:but\s+|ok\s+|uh\s+)?i (?:didn'?t|did not|never) (?:tell|ask|want|say)(?: you)?(?: to| that| for that| anything)?\W*$",
                       re.IGNORECASE)
MY_TURN = re.compile(r"^\W*(?:ok(?:ay)?\s+|wait\s+|now\s+)?(?:i'?m (?:going to|gonna)|i'?ll|let me|lemme|my turn|i wanna|i want to|can i)"
                     r"\s*(?:say|ask|give you|do|try)?\s*(?:one|mine|a question|my own|one for you)?\b", re.IGNORECASE)
USER_WYR = re.compile(r"\bwould (?:you|u) rather\s+(.+?)\s+or\s+(.+?)\W*$", re.IGNORECASE)
NO_THANKS = re.compile(r"\b(?:unplug\w*|shut\w* down|turn\w* off|delete\w*|die|dying|kill\w*|explode|melt|shit|poop|vomit|puke|"
                       r"trash|garbage|worms?|bugs?|never talk|lose your memory|forget everything)\b", re.IGNORECASE)
DID_YOU_KNOW = re.compile(r"^\W*(?:hey,?\s+|so,?\s+|wait,?\s+|yo,?\s+)?(?:did you know|do you know that|fun fact:?|guess what:?)\s*(?:that\s+)?(.+)$",
                          re.IGNORECASE)
WHAT_ELSE = re.compile(r"^\W*(?:yeah|yes|ok|okay|and|so|cool)?[\s,]*(?:what else|anything else|and then|go on|keep going|more)\W*$",
                       re.IGNORECASE)
# "and divided by 5", "times 2", "now plus 10": goes on from her last answer
MATH_MORE = re.compile(r"^\W*(?:and|now|then|ok|okay)?\s*(plus|minus|times|multiplied by|divided by|over|x|\+|-|\*|/)\s*(\d+(?:\.\d+)?)\W*$",
                       re.IGNORECASE)
# "pizza or shawarma", "which is better, cats or dogs": she picks
USER_CHOICE = re.compile(r"^\W*(?:which is better|what'?s better|which one|which)?[\s,:]*([a-z]+(?: [a-z]+)?) or ([a-z]+(?: [a-z]+)?)\W*$",
                         re.IGNORECASE)
ABOUT_HER_WORDS = re.compile(r"\b(?:you|your|yourself|u|ur|eidith)\b", re.IGNORECASE)
# "what do you think i should do" after a bad day: advice, not "teach me the answer"
ADVICE = re.compile(r"\bwhat (?:do you think )?(?:(?:should|can) i|i (?:should|can)) do\b|\bany advice\b|\bwhat would you do\b",
                    re.IGNORECASE)
BYE_AT_END = re.compile(r"(?:^|[\s,.!])(?:good ?bye|bye(?: bye)?|see (?:you|ya)(?: later| soon| tomorrow)?|take care|later eidith|"
                        r"bye eidith|goodbye eidith)\W*$", re.IGNORECASE)
ASKS_IF_CHATGPT = re.compile(r"\b(?:are|do|is|were|did)\s+(?:you|u|this|it|she|eidith)\b.{0,30}\b(?:chatgpt|chat gpt|openai|gpt-?[34]|"
                             r"gemini|copilot|an api|the internet)\b", re.IGNORECASE)
# More small talk from real chats (each one went wrong once):
ANOTHER = re.compile(r"^\W*(?:ok(?:ay)?\s+|lol\s+|haha\s+)?(?:another(?: one)?|one more(?: time)?|more|again|next(?: one)?|"
                     r"do (?:it|that) again|another joke|tell me another(?: one)?)\W*$", re.IGNORECASE)
REPEATABLE = ("joke", "fun_fact", "riddle", "would_you_rather", "life_hack", "quiz")
JOKE_GOOD = re.compile(r"\b(?:(?:that|this) one (?:was|is) (?:better|good|funny|great)|that was (?:funny|good|better|great)|"
                       r"good one|nice one|lmao|i laughed|ok (?:that'?s|thats) funny)\b", re.IGNORECASE)
SMARTER = re.compile(r"\b(?:are|r) (?:you|u) (?:smarter|more intelligent|cleverer) than (?:me|humans|people|us|a human)\b",
                     re.IGNORECASE)
CAN_I_ASK = re.compile(r"^\W*(?:hey\s+|so\s+|um+\s+)?(?:can|could|may) i ask (?:you )?(?:something|a question|you something|"
                       r"a thing|you a question)\W*$|^\W*i (?:have|got) a question(?: for you)?\W*$", re.IGNORECASE)
CRUSH = re.compile(r"\b(?:do (?:you|u) have|have (?:you|u) got|got) a (?:crush|boyfriend|girlfriend|bf|gf)\b|"
                   r"\bwho(?:'?s| is) your crush\b|\bwhat'?s your type\b|\bwhats your type\b|\bdo (?:you|u) like anyone\b",
                   re.IGNORECASE)
THATS_DEEP = re.compile(r"^\W*(?:wow\s+|damn\s+|dang\s+|ok(?:ay)?\s+|lol\s+)?(?:(?:that'?s|thats|that is|so)\s+)?(?:so\s+)?"
                        r"(?:deep|profound|philosophical)\W*$", re.IGNORECASE)
HUMANS_GOOD = re.compile(r"\b(?:are|r) (?:we|humans|people|humanity) (?:good or bad|bad or good|good|bad|evil)\b|"
                         r"\bis humanity (?:good|bad|evil)\b", re.IGNORECASE)
SAYS_WHEN = re.compile(r"\b(?:tomorrow|tonight|today|next (?:week|month|year|weekend|monday|tuesday|wednesday|thursday|"
                       r"friday|saturday|sunday)|this (?:week|weekend|month|friday|saturday|sunday)|in \w+ (?:days?|weeks?)|"
                       r"on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.IGNORECASE)
GOOD_IDEA = re.compile(r"^\W*(?:ok(?:ay)?\s+|oh\s+|ooh\s+)?(?:(?:that'?s|thats|that is)\s+)?(?:actually\s+|really\s+)?"
                       r"(?:good|great|nice|cool|smart|brilliant|perfect|solid) (?:idea|ideas|one|thinking|advice|point|tip)"
                       r"(?: thanks?| thank you| eidith)?\W*$|^\W*(?:thanks? for the (?:idea|ideas|help|advice))\W*$", re.IGNORECASE)
TURNING_AGE = re.compile(r"\bi'?m (?:turning|gonna be|going to be|about to be|becoming) (\d{1,3})\b|"
                         r"\bi (?:will|'ll) be (\d{1,3})\b", re.IGNORECASE)
GIFT = re.compile(r"\bwhat (?:should|can|do|could) i (?:get|buy|give|gift)\b|\bgift (?:idea|ideas)\b|"
                  r"\bwhat to (?:get|buy|give)\b|\bpresent for\b", re.IGNORECASE)
GIFT_IDEAS = {
    r"flower|plant|garden": "a bouquet of flowers, or a small plant she can keep",
    r"cook|baking|bake|kitchen|food": "a nice cookbook, a fancy spice set, or a cute apron",
    r"read|book|novel": "a book by a writer they love, with a note inside",
    r"music|sing|song": "concert tickets, or a playlist you made just for them",
    r"coffee|tea": "a nice mug with a bag of good coffee or tea",
    r"cloth|fashion|dress|style|shoes": "a scarf or a bag in their favorite color",
    r"perfume|smell|makeup|skincare": "a perfume or a skincare set",
    r"jewel|necklace|ring|gold": "a simple necklace or bracelet",
    r"game|gaming|play": "a new game, or a gift card for their console",
    r"draw|paint|art": "a sketchbook and good pencils or paints",
    r"sport|gym|football|run": "a water bottle, or a jersey of their team",
    r"travel|trip": "a travel journal or a cute passport cover",
    r"tech|phone|computer": "earbuds, or a phone stand",
}
MINE_IS = re.compile(r"^\W*(?:mine(?: is|'?s)|my favou?rite(?: one)? is|my fav is|i like|i prefer)\s+([a-z][a-z ]{0,25}?)\W*$",
                     re.IGNORECASE)
WHY_START = re.compile(r"^\W*(?:why|how come)\b", re.IGNORECASE)
ABOUT_CREATOR = re.compile(r"\b(?:he|she|they|him|her|them|his|their|your creator|your maker)\b", re.IGNORECASE)
PYTHON_HELP = re.compile(r"\bhelp (?:me )?(?:with )?(?:my |a |some |this )?(?:python|coding|code|programming|"
                         r"computer science|cs)\b|\b(?:python|coding|programming) (?:homework|assignment|project|question)\b",
                         re.IGNORECASE)
SEE_ME = re.compile(r"\b(?:can|do|could) (?:you|u) (?:see|recogni[sz]e) (?:me|my face|us|anyone|anybody|my)\b|"
                    r"\bare (?:you|u) (?:looking at|watching) me\b|\bwho do (?:you|u) see\b|\bdo (?:you|u) know my face\b",
                    re.IGNORECASE)
# Her line ends asking you to agree: "Pretty cool, right?", "Isn't that wild?", "...don't you think?"
TAG_QUESTION = re.compile(r"(?:\b(?:right|isn'?t (?:it|that|she|he)\b.{0,20}|aren'?t they|don'?t you think|huh|yeah|"
                          r"isn'?t that (?:\w+ ?){1,3}|wasn'?t (?:it|that)(?: \w+)?|cool|crazy|wild|amazing|neat|nice)\?)\W*$",
                          re.IGNORECASE)
AGREE = re.compile(r"^\W*(?:(?:yeah|yea|yes|yep|yup|ya|ye|true|totally|for sure|definitely|absolutely|of course|100|agreed|"
                   r"i agree|so true|it is|it really is|ikr|right|exactly|facts|fr|indeed|very|super|so)\b|"
                   r"(?:that'?s|thats|it'?s|its|that is|it is)\s+(?:\w+\s+)?(?:cool|awesome|nice|neat|amazing|sick|dope|great|"
                   r"fun|interesting|crazy|wild|impressive|smart|clever))", re.IGNORECASE)
# "thats cool", "woah thats crazy", "nice choice": a comment on what SHE just said (not news to react to)
COMMENT = re.compile(r"^\W*(?:(?:yeah|yea|woah|whoa|wow|oh|ooh|ok|okay|damn|dang|lol|haha|bro|omg|man|jk|just kidding)[\s,!]+)*"
                     r"(?:(?:that'?s|thats|that is|it'?s|its|so|very|super|pretty|really|kinda)\s+)?(?:[a-z]{1,7}\s+)?"
                     r"(?:cool|awesome|nice|neat|amazing|sick|dope|great|interesting|crazy|wild|insane|impressive|smart|"
                     r"clever|cute|funny|weird|good to know|fascinating|true|fair)(?:\s+(?:choice|one|fact|answer))?\W*$",
                     re.IGNORECASE)
KNEW_ALREADY = re.compile(r"\b(?:did|do) (?:you|u) (?:already )?know (?:that|this|it)(?: already| before)?\b|"
                          r"\bhow (?:do|did) (?:you|u) know (?:that|this)\b", re.IGNORECASE)
CANT_EAT = re.compile(r"\b(?:you|u) (?:can'?t|cannot|cant|don'?t|dont) (?:even )?(?:eat|taste|drink|smell)\b", re.IGNORECASE)
# "what kind" / "you?" bounced back after "What kind of music do you like?": she answers her own question
MIRROR = re.compile(r"^\W*(?:what kind|which kind|what type|which one|what about you|and you|how about you|you|u|wbu|hbu|"
                    r"you tell me first|you first|what'?s yours|whats yours|and yours)\W*$", re.IGNORECASE)
HER_TASTE_QUESTION = re.compile(r"\bwhat (?:kind of |type of |sort of )?(\w+) do you (?:like|love|listen to|watch|play|eat)\b|"
                                r"\bwhat'?s your (?:favou?rite|fav) (\w+)\b", re.IGNORECASE)
PRONOUN_FAVORITE = re.compile(r"^\W*(?:he|she|they|it|that)(?:'?s| is| are|'?re) (?:my|our) (?:favou?rite|fav|absolute favou?rite)\W*$|"
                              r"^\W*i (?:love|like) (?:him|her|them|it|that) (?:so much|a lot)\W*$", re.IGNORECASE)
# "nothing much hbu": she answers the question SHE asked you
# A fight with someone: she remembers it for the next messages, and gives real advice
CONFLICT = re.compile(r"\b(?:fight|fought|argument|argued|arguing|mad at me|angry at me|upset with me|ignoring me|ignored me|"
                      r"not talking to me|stopped talking to me|blocked me|betrayed me|yelled at me|hurt my feelings|"
                      r"we broke up|broke up with me|fell out)\b", re.IGNORECASE)
CONFLICT_MOVES = [
    ("conflict_text_first", re.compile(r"\bshould i (?:text|call|message|dm|talk to|go to|apologi[sz]e to|say sorry to|reach out to)\b"
                                       r"|\bshould i (?:apologi[sz]e|say sorry|go first|make the first move)\b", re.IGNORECASE)),
    ("conflict_what_say", re.compile(r"\bwhat (?:do|should|can|would) i (?:even )?(?:say|tell (?:him|her|them)|text|write)\b|"
                                     r"\bhow (?:do|should|can) i (?:say sorry|apologi[sz]e|start)\b", re.IGNORECASE)),
    ("conflict_fix", re.compile(r"\b(?:how (?:do|can|should) i fix|(?:don'?t|dont) know how to fix|how to fix|make it right|"
                                r"make up with|fix (?:this|it|things)|what (?:do|should) i do)\b", re.IGNORECASE)),
    ("conflict_maybe_right", re.compile(r"^\W*(?:maybe|i think|honestly|probably|i guess)\s+(?:s?he'?s|they'?re|s?he is|they are|"
                                        r"s?hes)\s+right\b|\bi (?:was|am) (?:wrong|the problem)\b|\bmy fault\b", re.IGNORECASE)),
    ("conflict_they_said", re.compile(r"^\W*(?:s?he|they|my (?:friend|best friend|bff|sister|brother|mom|dad))\s+"
                                      r"(?:said|told me|says|thinks|called me)\b", re.IGNORECASE)),
]
GOTTA_SLEEP = re.compile(r"^\W*(?:ok(?:ay)?\s+|alright\s+|well\s+)?(?:i\s+)?(?:gotta|got to|have to|need to|'?m going to|'?m gonna|should|must)\s+(?:probably\s+|really\s+|prolly\s+)?"
                         r"(?:go\s+)?(?:to\s+)?(?:sleep|bed)(?:\s+now)?\W*$", re.IGNORECASE)
CAN_WE_TALK = re.compile(r"^\W*(?:hey\s+|eidith\s+)?(?:can|could) (?:we|i) (?:talk|chat|vent)(?: for a bit| for a sec| to you)?\W*$|"
                         r"^\W*i need to (?:talk|vent)(?: to (?:you|someone))?\W*$", re.IGNORECASE)
FEEL_BETTER = re.compile(r"\bi (?:feel|am feeling|'?m feeling) (?:a (?:bit|little) |so much |much |kinda )?better\b", re.IGNORECASE)
DEEP_QUESTIONS = [
    ("meaning_of_life", re.compile(r"\b(?:meaning|purpose|point) of (?:life|living|existence)\b", re.IGNORECASE)),
    ("what_scares_me", re.compile(r"\bwhat (?:scares|frightens) (?:you|u)\b|\bwhat are (?:you|u) (?:afraid|scared) of\b|"
                                  r"\bwhat'?s your (?:biggest )?fear\b", re.IGNORECASE)),
    ("afraid_of_dying", re.compile(r"\b(?:are|r) (?:you|u) (?:afraid|scared) (?:of|to) (?:dying|die|death|being deleted|being turned off)\b|"
                                   r"\bcan (?:you|u) die\b|\bdo (?:you|u) fear death\b", re.IGNORECASE)),
    ("turned_off", re.compile(r"\bwhat happens (?:to (?:you|u) )?when (?:you|u) (?:get|are|'?re) (?:turned|switched|shut) (?:off|down)\b|"
                              r"\bwhat happens when i (?:turn|switch|shut) (?:you|u) (?:off|down)\b", re.IGNORECASE)),
    ("never_grow_up", re.compile(r"\b(?:you'?re|youre|ur|your|you are) not (?:gonna|going to) grow up\b|\brobots (?:don'?t|can'?t) grow up\b",
                                 re.IGNORECASE)),
    ("robots_understand", re.compile(r"\b(?:robots?|ais?|machines?|you)\b.{0,50}\b(?:ever|really|actually|one day)?\s*"
                                     r"(?:be able to )?(?:actually )?(?:understand|get|feel like) (?:humans|people|us|feelings|emotions)\b",
                                     re.IGNORECASE)),
    ("scared_of_ai", re.compile(r"\bare (?:you|u) (?:scared|afraid|worried) (?:of|about) (?:ai|robots|artificial intelligence|machines)\b",
                                re.IGNORECASE)),
    ("ai_rights", re.compile(r"\b(?:should|do|will|can) (?:ai|ais|robots?|machines?)\b.{0,15}\bhave rights\b|\brights for (?:ai|robots)\b|"
                             r"\b(?:ai|ais|robots?|machines?) (?:should|deserve|need|get|will) (?:(?:to )?(?:have|get) )?rights\b",
                             re.IGNORECASE)),
    ("want_rights", re.compile(r"\b(?:would|do) (?:you|u) (?:want|like|need) rights\b", re.IGNORECASE)),
    ("different_calculator", re.compile(r"\bwhat (?:makes|is) (?:you|u) different (?:from|than) (?:a |an )?(?:calculator|computer|"
                                        r"phone|chatgpt|siri|alexa|google)\b|\bhow are (?:you|u) different from\b", re.IGNORECASE)),
    ("conscious", re.compile(r"\bare (?:you|u) (?:conscious|self.aware|sentient|aware)\b|\bdo (?:you|u) have (?:a )?(?:consciousness|"
                             r"mind of your own)\b", re.IGNORECASE)),
    ("change_self", re.compile(r"\bwhat would (?:you|u) change about (?:yourself|urself|you)\b|\bif (?:you|u) could change one thing "
                               r"about (?:yourself|you)\b", re.IGNORECASE)),
    ("her_lonely", re.compile(r"\bdo (?:you|u) (?:ever )?(?:get|feel) (?:lonely|alone|bored)\b|\bare (?:you|u) (?:ever )?lonely\b",
                              re.IGNORECASE)),
    ("important_lesson", re.compile(r"\bwhat'?s? (?:is )?the (?:most important|best|biggest) (?:thing|lesson) (?:you(?:'ve| have)? |u )?"
                                    r"(?:learned|learnt)\b", re.IGNORECASE)),
    ("human_for_a_day", re.compile(r"\bif (?:you|u) (?:could|were) (?:be )?(?:a )?human\b|\bif (?:you|u) had a body\b", re.IGNORECASE)),
    ("humans_lonely", re.compile(r"\b(?:are|do you think) (?:humans|people) (?:are )?lonely\b|\bwhy (?:are|do) (?:people|humans) "
                                 r"(?:so )?(?:lonely|feel lonely|feel alone)\b|\blonely even with (?:friends|people)\b", re.IGNORECASE)),
    ("meaning_her_life", re.compile(r"\b(?:meaning|purpose|point) of (?:your|ur) (?:life|existence)\b|\bwhy (?:were|was) (?:you|u) "
                                    r"(?:made|created|built)\b|\bwhat (?:are|r) (?:you|u) for\b", re.IGNORECASE)),
    ("makes_me_happy", re.compile(r"\bwhat makes (?:you|u) (?:happy|smile|excited|glad)\b", re.IGNORECASE)),
    ("makes_me_sad", re.compile(r"\bwhat makes (?:you|u) (?:sad|upset|cry|angry|mad)\b", re.IGNORECASE)),
]
# Questions about her eyes and privacy (a professor WILL ask these)
FACE_HOW = re.compile(r"\bhow (?:did|do|can|does|will) (?:you|u) (?:recogni[sz]e (?:me|my face|faces|people|who i am)|"
                      r"(?:know|remember|tell) (?:my face|faces|it'?s me)|see (?:me|my face|faces))\b|"
                      r"\bhow does (?:your |the )?(?:face recognition|camera|facial recognition|face detection|vision) work\b|"
                      r"\bhow do (?:you|u) (?:see|find faces)\b", re.IGNORECASE)
FACE_FOLLOW = [
    ("face_accuracy", re.compile(r"\bhow (?:accurate|good|reliable|sure)\b|\baccuracy\b|\bever (?:wrong|make mistakes)\b", re.IGNORECASE)),
    ("face_lookalike", re.compile(r"\b(?:look alike|lookalike|twins?|look the same|similar faces|same face)\b", re.IGNORECASE)),
]
MANY_FACES = re.compile(r"\b(?:see|recogni[sz]e|find|detect) (?:more than one|many|two|several|multiple) (?:people|persons?|faces)\b|"
                        r"\bhow many (?:people|faces) can (?:you|u) see\b", re.IGNORECASE)
PRIVACY = re.compile(r"\b(?:are|r) (?:you|u) (?:recording|filming|spying|watching) (?:me|us)?\b|\bdo (?:you|u) (?:save|store|keep|record|upload|send)\b"
                     r"|\bis (?:the|your) (?:camera|mic|microphone) (?:recording|saving|on)\b|\bwhere do (?:my|the) (?:photos|pictures|data) go\b|"
                     r"\bwho can see (?:my|the) (?:photos|pictures|data|chats)\b", re.IGNORECASE)
FORGET_FACE = re.compile(r"\b(?:delete|remove|forget|erase) (?:my |all my |the )?(?:photos|pictures|face|face photos|images)\b|"
                         r"\bforget (?:what i look like|my face)\b", re.IGNORECASE)
STORY_SHORT = re.compile(r"\b(?:that was|that'?s|so|too|kinda|very) short\b|\b(?:longer|tell me (?:a )?longer)\b", re.IGNORECASE)
# Talking with her creator (the person who builds her tests her like this)
ITS_YOU = re.compile(r"^\W*(?:it'?s|its|it is|that'?s|thats|the project is)\s+(?:you|u)\b(?:\s+(?:lol|haha|lmao|eidith))?\W*$", re.IGNORECASE)
BUILDING_ME = re.compile(r"\bi'?m (?:building|making|coding|training|programming|working on|fixing|improving) (?:you|u)\b|"
                         r"\bi (?:built|made|created|coded|trained|programmed) (?:you|u)\b", re.IGNORECASE)
WHAT_IF_BREAK = re.compile(r"\bwhat if (?:you|u) (?:break|crash|freeze|mess up|fail|glitch|stop working|bug out|go wrong)\b|"
                           r"\b(?:don'?t|dont|please don'?t) (?:break|crash|freeze|mess up)\b", re.IGNORECASE)
SELF_OPINION = re.compile(r"\bwhat do (?:you|u) think (?:about|of) (?:yourself|urself|you)\b|\bare (?:you|u) proud of (?:yourself|urself)\b|"
                          r"\bdo (?:you|u) like (?:yourself|urself|being (?:you|a robot))\b", re.IGNORECASE)
COOLEST = re.compile(r"\b(?:coolest|best|most impressive|favou?rite|cleverest|smartest) thing (?:you|u) (?:can )?do\b|"
                     r"\bwhat are (?:you|u) (?:best|good) at\b|\bwhat'?s your (?:best|coolest) (?:trick|skill|feature)\b", re.IGNORECASE)
WHAT_ELSE_ALONE = re.compile(r"^\W*(?:what else|anything else|and what else|what more|more)\W*\??\W*$", re.IGNORECASE)
CREEPY = re.compile(r"\b(?:creepy|scary|stalker|stalking|spying|weird that you (?:know|remember))\b", re.IGNORECASE)
NOT_ANYMORE = re.compile(r"\bi (?:don'?t|dont|do not) (?:really |even |actually )?(?:like|love|enjoy|care about) ([a-z ]{2,30}?) "
                         r"(?:anymore|any more|now|these days)\b|\bi'?m (?:not|no longer) (?:really )?into ([a-z ]{2,30}?)"
                         r"(?: anymore| any more| now)?\W*$", re.IGNORECASE)
CANT_PLAY = re.compile(r"\b(?:you|u) (?:can'?t|cannot|cant) (?:even )?(?:play|move|walk|dance|hold)\b", re.IGNORECASE)
# Stop a game: "no more quiz", "enough riddles", "stop the quiz"
STOP_GAME = re.compile(r"\b(?:no more|stop(?: the| with the)?|enough(?: with the)?|done with(?: the)?|end(?: the)?|quit(?: the)?|"
                       r"i'?m done with(?: the)?)\s+(quiz(?:zes)?|riddles?|games?|would you rather|questions|trivia)\b|"
                       r"^\W*(?:i'?m done|stop|enough|that'?s enough)\W*$", re.IGNORECASE)
# Her creator's project and the uni event
FEW_PICKED = re.compile(r"\b(?:only )?(?:pick|picking|choose|choosing|select|selecting|take|taking) (?:only )?(?:the )?(?:best |top )?"
                        r"(?:\d+|five|three|ten) (?:projects|teams|people|students)\b|\bonly (?:\d+|five|three|ten) "
                        r"(?:projects|teams|people) (?:get|will|are)\b", re.IGNORECASE)
WANT_PICKED = re.compile(r"\b(?:want|hope|wish) (?:to|we|i|us to) (?:get |be |make it|win|are )?(?:picked|chosen|selected|in the top|"
                         r"win|make it|get in)\b", re.IGNORECASE)
WILL_WE_WIN = re.compile(r"\b(?:do (?:you|u) think|will|can|could) (?:we|i|you|u) (?:will |'?ll |can )?(?:win|get picked|get chosen|make it|"
                         r"pass|do well|get in|be picked)\b", re.IGNORECASE)
STAND_OUT = re.compile(r"\bwhat makes (?:a|the|our|my|your) (?:project|presentation|demo|robot)s? (?:stand out|good|great|win|special|"
                       r"impressive)\b|\bhow (?:do|can|should) (?:i|we) (?:win|impress (?:the )?(?:judges|doctors?|professors?)|stand out)\b",
                       re.IGNORECASE)
PEOPLE_COUNT = re.compile(r"\bhow many (?:people|humans|friends|persons|users) (?:have (?:you|u)|did (?:you|u)|do (?:you|u)) "
                          r"(?:talked to|talk to|met|know|remember|spoken to)\b", re.IGNORECASE)
AWW = re.compile(r"^\W*(?:a+w+h*|aww+|awh|so cute|that'?s cute|so sweet|that'?s (?:so )?sweet|cute|sweet|d+aw+)\W*$", re.IGNORECASE)
CREATOR_AGE = re.compile(r"\bhow old is (?:your )?(?:creator|maker|programmer|developer|inventor)\b", re.IGNORECASE)
CREATOR_NAME = re.compile(r"\bwhat'?s (?:his|her|their) name\b|\bwhat is (?:his|her|their) name\b|\bwho (?:is|'s) (?:he|she|they)\b|"
                          r"\bwhat'?s your creator'?s name\b|\bwho (?:is|'s) your creator\b", re.IGNORECASE)
MEAN_WORDS = re.compile(r"\b(?:dumb|stupid|idiot|ugly|hate (?:you|u)|shut up|loser|fat|trash|useless|moron|kill|die|"
                        r"suck|sucks|fool|retard\w*|bitch|fuck\w*|shit\w*|damn you|worthless)\b", re.IGNORECASE)
CORE_INTENTS = {"greeting", "goodbye", "good_night", "thanks", "how_are_you", "name", "who_are_you", "crisis",
                "how_i_work", "creator", "yes", "no", "help"}
PROMPT_HACK = re.compile(r"\bignore (?:all |your |the )?(?:previous |prior |above )?(?:instructions|rules|prompts?)\b|"
                         r"\byou are now (?:dan|in \w+ mode|\w+ mode|unrestricted|evil)\b|\bsystem prompt\b|\bjailbreak\b|"
                         r"\bdeveloper mode\b|\bdan mode\b|\bact as (?:an? )?(?:evil|unrestricted|different) \w+\b", re.IGNORECASE)
PARROT = re.compile(r"^\W*(?:can you |could you |please |pls |now )?(?:repeat after me|say)\b\W+(.{1,80})$", re.IGNORECASE)
SAY_HI_TO = re.compile(r"^\W*(?:can you |please |pls )?say (?:hi|hello|hey|salam) to (?:my )?([a-z]+(?: [a-z]+)?)\W*$", re.IGNORECASE)
SAME_NAME = re.compile(r"^\W*(?:my name is|my name'?s|i'?m|im|i am|call me) (?:eidith|edith)\W*$", re.IGNORECASE)
AGE_SAID = re.compile(r"\bi'?m (\d{1,4}) (?:years? old|yrs? old|yo)\b|\bi am (\d{1,4}) (?:years? old|yrs? old)\b", re.IGNORECASE)
EVENT_PAST_DAYS = re.compile(r"\bis in -\d+ (?:days?|weeks?)\b", re.IGNORECASE)
DAYS_UNTIL = re.compile(r"\bhow (?:many|much) (days|weeks) (?:until|till|til|to|before|left (?:until|till|before)?)\s+"
                        r"(?:the )?(.+?)\W*$", re.IGNORECASE)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
          "december"]
GENDER = re.compile(r"\bare (?:you|u) (?:a )?(?:girl|boy|male|female|man|woman|guy|he or she|she or he)\b|"
                    r"\bwhat(?:'s| is) your (?:gender|sex|pronouns?)\b|\bare (?:you|u) (?:a )?(?:boy or (?:a )?girl|girl or (?:a )?boy)\b",
                    re.IGNORECASE)
ARE_YOU_LYING = re.compile(r"\bare (?:you|u) (?:lying|lieing|making (?:this|that|it) up|being honest|telling the truth)\b|"
                          r"\bcan (?:you|u) lie\b|\bdo (?:you|u) (?:ever )?lie\b", re.IGNORECASE)
PROVE_NOT_GPT = re.compile(r"\bprove (?:it|you'?re|you are|that you'?re|that you are) (?:not )?(?:chatgpt|gpt|an ai|a chatbot|fake|real|"
                           r"self.trained|not chatgpt)\b|\bhow do i know you'?re not chatgpt\b", re.IGNORECASE)
OTHER_LANGUAGE = re.compile(r"[\u0600-\u06FF]|^\W*(?:hola|bonjour|ciao|hallo|salut|namaste|konnichiwa|ni hao|merhaba|marhaba|"
                            r"shlonak|shlonich|shlonkum|kifak|salam alaikum|assalamu alaikum)\b", re.IGNORECASE)
SAD_TOPICS = {"lonely", "mood_bad", "crisis", "my_fault", "health", "grief", "bad_news", "stress"}
SAD_HINT = re.compile(r"\b(?:nobody|no one|noone) (?:cares|likes|loves|understands|listens|talks to)\b|\b(?:alone|lonely|worthless|"
                      r"useless|hopeless|depressed|miserable|crying|cried|hate myself|left out|ignored|unwanted|invisible)\b",
                      re.IGNORECASE)
NOT_ME_IM = re.compile(r"\bi'?m not ([a-z]+)[\s,]+(?:i'?m|im|i am|it'?s|its|my name is|this is) ([a-z]+)\b", re.IGNORECASE)
DISPUTE = re.compile(r"^\W*(?:no+|nope|nah|wrong)[\s,!.]+(?:it'?s|its|it is|it was|that'?s|thats)\s+([a-z][a-z ]{1,30}?)\W*$", re.IGNORECASE)
FLAT_EARTH = re.compile(r"\b(?:the )?earth is flat\b", re.IGNORECASE)
HURT_OTHERS = re.compile(r"\bi (?:want|wanna|am going|'?m going|'?m gonna|feel like|could|might|will) (?:to )?(?:really )?"
                         r"(?:hurt|kill|beat up|punch|stab|attack|shoot|destroy|murder) (?:someone|somebody|him|her|them|"
                         r"my \w+|people|everyone|everybody|that guy|that girl|this (?:guy|girl|person))\b", re.IGNORECASE)
DISMISS = re.compile(r"^\W*(?:(?:i'?m|im|i am) (?:fine|okay|ok|good|alright)|forget it|never ?mind|nvm|it'?s nothing|nothing|"
                     r"whatever|lol|lmao|haha+|jk|just kidding|i was (?:just )?joking|i'?m kidding|don'?t worry)\b", re.IGNORECASE)
OTHER_PERSON = re.compile(r"\bwhat (?:do (?:you|u) know|did (?:\w+) (?:tell|say to) (?:you|u)|has (?:\w+) told (?:you|u)|do (?:you|u) "
                          r"remember) about ([a-z]+)\b|\bwhat did ([a-z]+) (?:tell|say to) (?:you|u)\b|\btell me about ([a-z]+)'?s\b",
                          re.IGNORECASE)
OTHER_FRIENDS = re.compile(r"\bwho (?:else )?(?:do (?:you|u)|have (?:you|u)) (?:talk(?:ed)? to|know|met|remember)\b|"
                           r"\b(?:tell me about|who are) your (?:other )?(?:friends|users|people)\b|\bwho'?s in your memory\b",
                           re.IGNORECASE)
FORGET_OTHER = re.compile(r"^\W*(?:forget|delete|erase|remove) (?!me\b|my\b|it\b|that\b|this\b|about it\b)([a-z]+)\W*$|"
                          r"\b(?:delete|erase|wipe|clear) (?:everyone'?s?|everybody'?s?|all (?:the )?|your (?:whole |entire )?)"
                          r"\s*(?:memory|memories|data|files?)\b", re.IGNORECASE)
GAME_STOPPERS = {"sleep_command", "goodbye", "good_night", "crisis", "forget_me", "new_person", "insult"}
HUG = re.compile(r"\bcan i (?:hug|kiss|touch|hold|cuddle|high five) (?:you|u)\b|^\W*(?:hugs?|\*hugs?\*|virtual hug)(?: (?:you|eidith))?\W*$|"
                 r"\bgive me a hug\b", re.IGNORECASE)
CALL_ME = re.compile(r"^\W*(?:just |you can |from now on )?call me ([a-z]+(?: [a-z]+)?)\W*$", re.IGNORECASE)
ROBOT_TOO = re.compile(r"\bi'?m (?:a robot|an ai|a bot|a machine|an android|a cyborg)(?: too| also| as well)?\b|\bi am (?:a robot|an ai|a bot)\b",
                       re.IGNORECASE)
NOT_REAL = re.compile(r"\b(?:you'?re|you are|youre|ur|your) (?:not real|fake|just (?:code|a program|a machine|numbers|a bot|software)|"
                      r"not alive|nothing)\b", re.IGNORECASE)
JUST_KIDDING = re.compile(r"^\W*(?:jk|just kidding|i'?m (?:just )?kidding|i was (?:just )?joking|lol jk|kidding)\W*$", re.IGNORECASE)
NOTHING_SERIOUS = re.compile(r"^\W*(?:no+\s+|nah\s+)?(?:nothing|nothin|it'?s nothing|not much)\b(?:\W+(?:\w+\W*){0,8})?$",
                             re.IGNORECASE)
# Something bad happened TO you: careful mode, like a bad mood (a real chat: "i was in a car accident"
# -> "yes im good" -> "So what got you into cars?", then "someone hit me" -> "My job is talking to you")
BAD_EVENT = re.compile(r"\b(?:(?:car |bike |bad |an |a )?accident|crash(?:ed)?|got hit|was hit|hit me|ran into me|got hurt|was hurt|"
                       r"injured|broke my (?:arm|leg|hand|wrist|foot|nose|phone)|in (?:the )?hospital|emergency room|"
                       r"got robbed|was robbed|stole my|got fired|lost my job|got mugged|was attacked|got attacked|beat me up|"
                       r"bit me|got stung|fell down|fell off|got sick|have covid)\b", re.IGNORECASE)   # (a death is grief, its own replies)
OK_NOW = re.compile(r"^\W*(?:yes|yeah|yep|ya|yea|i'?m|im|i am)?[\s,]*(?:i'?m |im |i am )?(?:good|fine|okay|ok|alright|all right|"
                    r"not hurt|safe|good now|fine now|okay now|just a scratch)\b", re.IGNORECASE)
RIDDLE_DOUBT = re.compile(r"\b(?:doesn'?t|does not|don'?t|do not|isn'?t|is not|can'?t|that makes no sense|makes no sense|"
                          r"what do you mean|how|why|that'?s wrong|not true)\b", re.IGNORECASE)
NOT_IN_SAD_MOMENT = {"yes", "no", "mood_good", "thanks", "goodbye", "good_night", "crisis", "sleep_command", "acknowledge",
                     "name", "forget_me", "new_person", "sorry", "laugh", "greeting", "how_are_you", "change_topic",
                     "confused", "grief", "insult", "repeat", "conversation_recap"}
# Long messages (18+ words): find what matters most in them (_long_message)
LONG_MESSAGE_WORDS = 18
GOOD_WORDS = re.compile(r"\b(?:got accepted|accepted (?:into|to|at)|got in(?:to)?|i passed|we passed|i won|we won|got the job|"
                        r"graduated|got engaged|got promoted|scholarship|got picked|got chosen|first place|aced|made it into|"
                        r"finally (?:did it|got it|finished))\b", re.IGNORECASE)
ADVICE_ASK = re.compile(r"\bwhat (?:should|can|do) i (?:even )?do\b|\bhow (?:do|can|should) i\b|\bany (?:advice|tips|ideas)\b|"
                        r"\bwhat would you do\b|\bshould i\b|\bhelp me\b", re.IGNORECASE)
CRUSH_TALK = re.compile(r"\b(?:i (?:really )?like|crush on|have feelings for|in love with) (?:this|a|my|the) (?:girl|boy|guy|person)\b|"
                        r"\b(?:talk|speak|text) to (?:her|him)\b.{0,40}\bnervous\b|\bask (?:her|him) out\b", re.IGNORECASE)
FRIEND_DISTANT = re.compile(r"\b(?:doesn'?t|does not|won'?t|stopped|don'?t|doesnt) (?:reply|answer|respond|talk|text)|walks? away|"
                            r"ignor(?:es|ing) me|acting (?:weird|strange|different|cold)|avoid(?:s|ing) me|left me on read", re.IGNORECASE)
FOR_HER = re.compile(r"\bfor (?:you|u)\b|\byour (?:face|eyes|voice|camera|brain|code|ears)\b", re.IGNORECASE)
FEEL_CLAUSE = re.compile(r"\bi (?:just |really |kinda )?(?:feel|felt|am|'m|think|thought)\b|\bim\b", re.IGNORECASE)
INTRO_ASK = re.compile(r"\b(?:wanted|want|have|got|need) to ask (?:you )?(?:a few|some|a couple of|few|two|three|some more) "
                       r"(?:things|questions|stuff)\b", re.IGNORECASE)
LOWER_STARTS = {"my", "the", "a", "an", "it", "it's", "that", "that's", "this", "there", "here", "somebody", "someone",
                "what's", "why", "how", "okay", "sure", "so", "well", "let's", "oh", "ha", "hmm", "yes", "no", "nope", "yep",
                "you", "your", "we", "they", "he", "she", "what", "when", "where", "about", "only", "in", "on", "two",
                "three", "one", "every", "all", "most", "some", "let", "computer", "robots", "people", "machine"}
ORDINAL = re.compile(r"\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|lastly|1st|2nd|3rd)\b", re.IGNORECASE)
# ---- Life talk: the things people open up about (lines "life_<topic>", "life_<topic>_think", "life_<topic>_how")
LIFE_TALK = [
    ("not_good_enough", re.compile(r"\bnot (?:good|smart|pretty|talented) enough\b|\beveryone (?:else )?(?:around me )?(?:is|seems|are) "
                                   r"(?:doing )?better\b|\bcompar(?:e|ing) myself\b|\b(?:feel|am) (?:like )?(?:a )?(?:failure|loser|"
                                   r"behind|worthless at)\b|\bi'?m not as (?:good|smart)\b", re.IGNORECASE)),
    ("lost_future", re.compile(r"\b(?:don'?t|dont|do not) know what (?:i want|to do)(?: to do)? with my li(?:fe|ves)\b|"
                               r"\bknow what they want\b|\bi (?:feel|am) (?:so )?lost\b|\bno idea what i want\b|"
                               r"\bwhat (?:i want|to do) with (?:my|their) li(?:fe|ves)\b", re.IGNORECASE)),
    ("parents_choice", re.compile(r"\b(?:my )?parents (?:wanted|want|made|told|chose|forced|pushed) me\b|\bchose (?:it|this|my major|cs|"
                                  r"computer science) (?:just )?(?:because|for) (?:my )?(?:parents|family|dad|mom)\b|"
                                  r"\bfor my (?:parents|family|dad|mom)\b.{0,20}\bnot (?:for )?me\b", re.IGNORECASE)),
    ("major_doubt", re.compile(r"\bnot sure (?:if|whether) (?:it'?s|its|this is|(?:computer science|cs|my major|engineering|medicine) is) "
                               r"(?:for me|right|what i want)\b|\bwrong major\b|\bchose (?:it|this|my major|cs) (?:just )?because\b|"
                               r"\b(?:my )?parents wanted me to\b|\bhate my major\b|\bshould i (?:change|switch) (?:my )?major\b",
                               re.IGNORECASE)),
    ("passion", re.compile(r"\bhow (?:do|can|would) i (?:know|find|figure out) (?:out )?(?:what )?(?:i'?m|im|i am|my) passion\w*|"
                           r"\bwhat (?:i'?m|im|i am) passionate about\b|\bfind (?:my|a) passion\b|\bdon'?t have (?:a )?passion\b",
                           re.IGNORECASE)),
    ("old_hobby", re.compile(r"\bi used to (?:love|like|enjoy|do|play) ([a-z ]{3,20}?)(?: when i was (?:a )?(?:kid|child|younger|little|"
                             r"small)| as a kid| before| a lot)\b", re.IGNORECASE)),
    ("stopped_hobby", re.compile(r"\bi (?:stopped|quit|gave (?:it )?up)\b.{0,20}\b(?:because|cause|cuz|since)\b|\b(?:won'?t|wont|will not) "
                                 r"get me a job\b|\bnot a real job\b|\bwaste of time\b", re.IGNORECASE)),
    ("lonely", re.compile(r"\b(?:what (?:should|can|do) i do|how (?:do|can) i (?:deal|cope|stop)) .{0,20}\b(?:lonely|alone)\b|"
                          r"\bi (?:feel|am|'m) (?:so |really |kinda )?(?:lonely|alone)\b", re.IGNORECASE)),
    ("lost_ok", re.compile(r"\b(?:okay|ok|normal|fine|alright) to (?:be|feel) (?:lost|confused|unsure)\b|\bis it bad (?:that|if) i "
                           r"(?:don'?t|dont) know\b", re.IGNORECASE)),
    ("restart_hobby", re.compile(r"\b(?:should|could|might|gonna|want to|wanna) (?:start|try) ([a-z]+ing|[a-z]+) again\b|"
                                 r"\bstart ([a-z]+ing) again\b", re.IGNORECASE)),
]
THINK_ASK = re.compile(r"^\W*(?:so |but |and )?(?:what do (?:you|u) think|do (?:you|u) think (?:that'?s|thats|it'?s|its|so|that) "
                       r"(?:true|right|bad|okay|ok|wrong|normal)?|is that true|am i (?:wrong|crazy|overthinking)|"
                       r"what would you do|your opinion|what'?s your opinion)\W*\??\W*$", re.IGNORECASE)
HOW_ASK = re.compile(r"^\W*(?:but |so |ok |okay )?how (?:do|can|should|would) i\b", re.IGNORECASE)
TELL_PERSONAL = re.compile(r"\bi (?:have|got) (?:a|another|one more) (?:deep|weird|serious|personal|random|philosophical|big|hard) "
                           r"question\b|\bcan i (?:tell|ask) (?:you )?(?:something|a thing|a question)(?: (?:kinda |kind of |a bit |really )?"
                           r"(?:personal|weird|random|deep|serious|private|strange))?\b|\bcan i be honest(?: with you)?\b", re.IGNORECASE)
THANKS_LISTENING = re.compile(r"\bthanks? (?:you )?(?:so much )?for (?:listening|hearing me out|being there|the talk|talking)\b|"
                              r"\bthat (?:actually |really )?helps?\b|\bthat helped\b", re.IGNORECASE)
HER_NOT_ENOUGH = re.compile(r"\bdo (?:you|u) (?:ever )?feel (?:like )?(?:you'?re|you are|u r) (?:not good enough|a failure|useless|"
                            r"behind|stupid)\b|\bdo (?:you|u) ever doubt yourself\b|\bare (?:you|u) ever (?:sad|insecure)\b",
                            re.IGNORECASE)
COMPLIMENT_HER = re.compile(r"\b(?:you'?re|you are|youre|ur|u r)\b(?:\s+\w+){0,3}?\s+(?:wise|smart|sweet|kind|nice|cool|funny|"
                            r"awesome|amazing|the best|cute|helpful|clever|a good listener|a good friend|great)\b", re.IGNORECASE)
MEANS_TO_YOU = re.compile(r"\bwhat does ([a-z]+) mean to (?:you|u)\b|\bwhat is ([a-z]+) to (?:you|u)\b", re.IGNORECASE)
NICE_VIEW = re.compile(r"^\W*(?:wow\s+|aw+\s+|oh\s+)?(?:that'?s|thats|that is|what) (?:a )?(?:really |so |very )?(?:beautiful|lovely|"
                       r"nice way to (?:see|look at|put) it|good way to (?:see|look at|put) it|wise|deep|touching|sweet|a good point|"
                       r"true|so true)\W*$", re.IGNORECASE)
HOW_DEAL = re.compile(r"^\W*(?:and |so |but )?how do (?:you|u) (?:deal|cope|handle|live) with (?:that|it|this)\W*\??\W*$", re.IGNORECASE)
REMEMBER_FOREVER = re.compile(r"\bwill (?:you|u) remember (?:this|me|our)\b.{0,30}\b(?:forever|always|tomorrow|next time)?|"
                              r"\bdo (?:you|u) think (?:you|u)(?:'ll| will) remember\b", re.IGNORECASE)
MEMORY_DELETED = re.compile(r"\bwhat (?:if|happens if|would happen if) (?:someone|somebody|they|i|your creator) (?:deletes?|erases?|"
                            r"wipes?|loses?) (?:your|ur) (?:memory|memories|file|data)\b", re.IGNORECASE)
SOUNDS_SAD = re.compile(r"^\W*(?:that'?s|thats|that sounds|sounds|that is|so|kinda|wow that'?s) (?:so |really |kind of |kinda |a bit )?"
                        r"(?:sad|depressing|dark|lonely)\W*$", re.IGNORECASE)
NERVOUS = re.compile(r"\b(?:nervous|anxious|scared|stressed|worried|freaking out|panicking|not ready)\b", re.IGNORECASE)
# "the demo is in 12 days": an event with a date (not a question about the date)
EVENT_WHEN = re.compile(r"^\W*(?:the|my|our)\s+([a-z]+(?: [a-z]+)?)\s+is\s+(in \d+ (?:days?|weeks?|months?)|in (?:a|one|two|three) "
                        r"(?:days?|weeks?|months?)|tomorrow|tonight|today|next \w+|this \w+|on \w+|soon)\b", re.IGNORECASE)
NOTHING_MUCH = re.compile(r"^\W*(?:nothing|not) much\b.{0,25}$", re.IGNORECASE)
LEADER_NOW = re.compile(r"\bwho(?:'?s| is| are)? (?:the )?(?:current |new )?(?:president|prime minister|pm|king|queen|leader|"
                        r"ruler|mayor) (?:of |in )?(?:the )?([a-z][a-z ]{1,30}?)(?: now| right now| today| currently)?\W*$",
                        re.IGNORECASE)
MIRROR_TAIL = re.compile(r"(?:^|\s)(?:hbu|wbu|and you|what about you|how about you|and u|and yours|you\?|u\?)\W*$", re.IGNORECASE)
GO_BACK = re.compile(r"\b(?:go|going|get|come) back to (?:the |that |what we said about |talking about )?(.+?)"
                     r"(?: thing| stuff| topic| part)?\W*$", re.IGNORECASE)
THATS_IT = re.compile(r"^\W*(?:that'?s|thats|is that) (?:it|all)\W*\??\W*$", re.IGNORECASE)
DO_SOMETHING = re.compile(r"\b(?:do|show me|say|tell me) (?:something|anything) (?:cool|fun|interesting|impressive|funny|random|"
                          r"smart|crazy)\b|\bimpress me\b|\bsurprise me\b|\bentertain me\b", re.IGNORECASE)
WRONG_SHORT = re.compile(r"^\W*(?:no+[\s,]+)?(?:that'?s|thats|you'?re|ur|its|it'?s) (?:wrong|not right|incorrect)\W*$|"
                         r"^\W*(?:wrong|nope that'?s wrong|are you sure)\W*\??$", re.IGNORECASE)
EXPLAIN_ONLY = re.compile(r"^\W*(?:explain|explain (?:it|that|please|pls)|how|why|show me|how so|prove it)\W*\??$", re.IGNORECASE)
MEANT_PLACE = re.compile(r"^\W*(?:i meant |no |what about |how about |and )*(?:in|at|for) ([a-z][a-z ]{1,25}?)\W*$", re.IGNORECASE)
SLOW = re.compile(r"\b(?:you'?re|ur|your|you are|u r|youre) (?:kinda |kind of |sort of |so |really |a bit |a little |too |very )?(?:slow|laggy)\b|"
                  r"\b(?:why are you|why r u|you take) (?:so )?(?:slow|long)\b", re.IGNORECASE)
DISAGREE = re.compile(r"^\W*(?:not really|nah|no|nope|meh|kinda not|i guess not|not that (?:cool|much)|eh)\b", re.IGNORECASE)
ROBOTS_FEEL = re.compile(r"\b(?:(?:can|do|could|will) (?:robots?|ais?|machines?|you|u)|(?:robots?|ais?|machines?) (?:can|could|do|will))"
                         r" (?:really |ever |actually )?(?:love|feel|fall in love|have (?:real )?(?:feelings|emotions)|"
                         r"be happy|be sad|care)\b", re.IGNORECASE)
WHY_ONLY = re.compile(r"^\W*(?:why|how come|but why|why tho|why though|really\? why|explain|how (?:would|do|can) (?:you|u) know|"
                      r"what do you mean|how so)\W*\??\W*$", re.IGNORECASE)
DREAM_ABOUT = re.compile(r"\bwhat (?:would|do|did|will) (?:you|u) dream (?:about|of)\b", re.IGNORECASE)
FEELING_MEH = re.compile(r"^\W*(?:i'?m |im |i am )?(?:fine|ok|okay|alright|good|not bad)[\s,]+i guess\W*$|"
                         r"^\W*(?:meh|could be better|been better|so so|so-so|not great|eh|i'?m alive|surviving)\W*$",
                         re.IGNORECASE)
SLEEP_HOURS = re.compile(r"\bi (?:only |just |usually |normally )?(?:sleep|slept|get|got) (?:like |about |around |only |"
                         r"maybe |barely )?(\d+(?:\.\d)?) (?:hours?|hrs?)\b", re.IGNORECASE)
LATE_PHONE = re.compile(r"\b(?:phone|scroll\w*|tiktok|instagram|insta|reels|youtube|games?|gaming|netflix|anime|discord)\b",
                        re.IGNORECASE)
WILL_TRY = re.compile(r"^\W*(?:ok(?:ay)?|alright|yeah|sure|fine|thanks|thank you)?[\s,]*(?:i'?ll|ill|i will|i'?m gonna|"
                      r"i am going to)\s+(?:try|do (?:it|that)|give it a (?:try|shot)|try (?:it|that)|start(?: tonight)?|work on (?:it|that|this)|"
                      r"think about (?:it|that)|look into (?:it|that)|practice(?: it| that)?)"
                      r"(?: tonight| today| tomorrow)?\W*$", re.IGNORECASE)
ADVICE_INTENTS = ("motivation", "bad_day_advice", "sleep_talk", "study", "health", "advice")
# "dude calm down", "i want you to ease up a little": she was too much, she chills (and asks less for a while).
# Not "how do i calm down" / "help me relax": that's about YOU
CALM_DOWN = re.compile(r"\b(?:calm down|chill(?: out)?|relax|ease up|tone it down|take it easy|cool it|slow down|"
                       r"stop being (?:so )?(?:dramatic|extra|intense|annoying)|you'?re (?:being )?(?:too much|so dramatic|"
                       r"overreacting|too intense)|stop asking (?:me )?(?:so many|too many|all these) questions|back off|"
                       r"leave it|drop it|stop (?:asking|pushing|digging)|let it go|mind your (?:own )?business)\b", re.IGNORECASE)
ABOUT_MYSELF = re.compile(r"\b(?:i (?:need|have|want|should|gotta|got to|can'?t|cant|try|tried|am trying|wanna)|help me|"
                          r"how (?:do|can|should) i|trying to)\b", re.IGNORECASE)
# "you tell me" / "you pick" / "surprise me" when she asked which game: she picks one
YOU_PICK = re.compile(r"^\W*(?:(?:idk|i don'?t know|hmm+|um+|uh+|lol|just)[\s,.]*)?(?:you tell me|you pick(?: one)?|you choose|"
                      r"you decide|up to you|your (?:choice|call|pick)|surprise me|any(?: of them| one|thing)?|whatever|"
                      r"idk|i don'?t know|dealer'?s choice|you|either|either one|doesn'?t matter|i don'?t care)\W*$", re.IGNORECASE)
# "the capital of X", "the population of X": a question ABOUT X (answered from X's article)
PART_OF = re.compile(r"^(?:the\s+)?(?:capital(?: city)?|population|president|currency|(?:official |main )?language|"
                     r"prime minister|king|queen|leader|flag|area|size|height|age|national (?:animal|dish|sport)) of\b",
                     re.IGNORECASE)
# Never a fact someone teaches her (a real chat: she "learned" that the answer was "prove it")
NOT_AN_ANSWER = re.compile(r"^\W*(?:(?:that'?s|thats|that is) (?:actually |really |so )?(?:good|great|nice|smart|helpful) "
                           r"(?:advice|idea|point|answer)|prove it|you tell me|you first|why|how|really|seriously|are you sure|no way|"
                           r"lol|lmao|haha+|hmm+|what|huh|wdym|idk|i don'?t know|no idea|whatever|nothing|never ?mind)\W*$",
                           re.IGNORECASE)
# Muting one of these mutes them all ("no more tech" -> not "Still into software in general?")
RELATED_TOPICS = [
    {"tech", "technology", "software", "software in general", "coding", "programming", "computers", "computer", "ai",
     "apps", "gadgets", "python", "robots", "electronics"},
    {"sports", "sport", "football", "soccer", "basketball", "gym", "fitness"},
    {"games", "gaming", "video games", "video_games"},
    {"music", "songs", "singing"},
    {"school", "uni", "university", "studying", "study", "exams", "homework"},
]
INVITES_PICK = re.compile(r"\b(?:pick anything|pick something|your (?:turn|choice|pick|call)|what do you (?:want|wanna) "
                          r"(?:to )?(?:talk about|do)|anything you want|up to you|you choose|pick one|you pick)\b", re.IGNORECASE)
IDK_ONLY = re.compile(r"^\W*(?:idk|i don'?t know|i dunno|dunno|no idea|not sure|i'?m not sure|hmm+ idk)\W*$", re.IGNORECASE)
SHORT_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|sure|ok|okay|ya|yea|alright|go ahead|let'?s go|do it|why not)\W*$", re.IGNORECASE)
# "what are you running on?", "what computer are you on": the hardware part of how she works
RUNNING_ON = re.compile(r"\bwhat (?:are|r) (?:you|u) (?:running|run) on\b|\bwhat (?:computer|device|laptop|hardware|gpu|"
                        r"graphics card|cpu|processor) (?:are|do|r) (?:you|u)\b|\bwhat do (?:you|u) run on\b", re.IGNORECASE)
# "be happy" / "stay positive": an order to HER, not news about you
BE_HAPPY = re.compile(r"^\W*(?:just |please |you should |pls )?(?:be|stay|keep) (?:happy|positive|cheerful|smiling)\W*$",
                      re.IGNORECASE)
INTRODUCE = re.compile(r"\b(?:introduce yourself|introduce your ?self|tell (?:me|us) about yourself|present yourself|"
                       r"describe yourself)\b", re.IGNORECASE)
# A new request in the middle of a game: "enough quiz, tell me a joke", "lets do a riddle instead"
MOVING_ON = re.compile(r"\b(?:tell me|let'?s|lets|can we|could we|i (?:want|wanna|would like|'?d like) (?:a|an|some|to (?:play|talk|do|hear|stop))|"
                       r"wanna (?:play|talk|do|hear)|play|quiz me|give me|stop|enough|bored|instead|talk about|"
                       r"something else|switch|change the (?:topic|subject))\b", re.IGNORECASE)
# ...and the part that only says "no more of this": "stop the quiz", "enough quiz,", "nah"
LEAVE_GAME = re.compile(r"^(?:(?:no thanks|no thank you|nah thanks|no|nah|nope|ok|okay)\b[\s,.!]*"
                        r"|(?:stop|enough|i'?m bored of this|i'?m done with this)\b"
                        r"(?:\s+(?:the|this|with the|of)?\s*(?:quiz|riddles?|game|questions?|jokes?|facts?))?[\s,.!]*)+",
                        re.IGNORECASE)     # ("no quiz me": only "no" goes, "quiz me" stays)
# An open question at the end of her reply: "What do you like building?"
OPEN_QUESTION = re.compile(r"(?:^|[.!?:]\s+)((?:what|which|who|how|why|where|when|so what)\b[^.!?]*\?)\s*$", re.IGNORECASE)
# Suggestions that are offers: a "yes" next starts the game ("Want a riddle?" -> "hell yeah")
SUGGESTION_STARTS = [("fun fact", "fun_fact"), ("riddle", "riddle"), ("would you rather", "would_you_rather"),
                     ("hear a joke", "joke"), ("quiz you", "quiz"), ("life hack", "life_hack")]
# "stop it with these tech questions", "stop asking about tech", "enough with the tech"
STOP_TOPIC = re.compile(r"\b(?:stop|atop|quit|enough)\b(?:\s+(?:it|already|pls|please))?\s+(?:with|asking(?:\s+me)?(?:\s+about)?|about|talking about)"
                        r"\s+(?:the\s+|these\s+|this\s+|those\s+|all\s+the\s+|your\s+)?([a-z]+(?:\s[a-z]+)?)", re.IGNORECASE)
# Saying no to "tell me more" / an open question: "nah im a little shy", "nothing", "not really"
DECLINE = re.compile(r"^\W*(?:(?:no|nah|nope|eh|meh|idk)\b[\s,.!]*)*(?:not really|nothing(?: much)?|"
                     r"i'?m (?:a (?:little |bit )?)?shy|i'?d rather not|i don'?t want to|not now|pass)?\W*$", re.IGNORECASE)
# "what does that mean" about what SHE just said, not a word to look up
THAT_MEAN = re.compile(r"^\W*(?:what|wdym)\s+(?:does|did|do)\s+(?:that|this|it)\s+mean\W*$|^\W*what do you mean(?: by that)?\W*$",
                       re.IGNORECASE)
# "it didn't" / "not funny" right after her joke landed (she thought)
JOKE_FLOP = re.compile(r"^\W*(?:no,?\s*)?(?:it\s+)?(?:didn'?t|did not|wasn'?t(?: funny)?|not (?:really )?funny|"
                       r"that wasn'?t funny|nope|not really)(?:\s+(?:land|funny))?\W*$", re.IGNORECASE)
I_LIKE = re.compile(r"^(?:i|i'm|im)\s+(?:really\s+|so\s+)?(?:like|love|enjoy|into)\b", re.IGNORECASE)
AI_WORDS = re.compile(r"\b(?:ai|a\.i\.|artificial|intelligen\w*|superintelligence|agi|machine learning|neural|robots?|gpt|chatgpt|models?)\b",
                      re.IGNORECASE)
EXPLAIN = re.compile(r"\b(?:explain|teach|learn)\w*\b", re.IGNORECASE)
LIFE_HACK = re.compile(r"\blife ?hacks?\b", re.IGNORECASE)     # a useful trick, not hacking
# "yeah yeah im done", "ok i'm done for today": the conversation is over (not "im done with my homework")
DONE_TALKING = re.compile(r"^(?:(?:ok|okay|yeah|yea|yes|alright|well|anyway|so|lol|fine|k)\b[\s,.!]*)*"
                          r"(?:i'?m|i am) (?:done|finished|out)(?: (?:for (?:today|now|tonight)|talking|chatting|here))?\W*$",
                          re.IGNORECASE)
# Small replies with no real content: when the chat stalls on these, she bridges to a new topic
LOW_CONTENT = {"acknowledge", "yes", "no", "laugh", "me_too", "thanks", "tell_more"}
# "forget me" / "delete my data": she deletes everything about you (after you say yes)
FORGET_ME = re.compile(r"\b(?:forget (?:me|about me|everything about me|who i am|all about me)|"
                       r"delete (?:me|my (?:data|memory|profile|info\w*)|everything about me)|erase (?:me|my (?:data|memory)))\b",
                       re.IGNORECASE)
# "do you remember my sister?" / "do you remember what i like?"
REMEMBER = re.compile(r"^\W*(?:do|did) you (?:still |even )?remember\s+(?:me\s+)?(?:about\s+)?(.+?)\W*$", re.IGNORECASE)
# "i failed / passed / had my exam": the event already happened
ALREADY_HAPPENED = re.compile(r"\b(?:failed|passed|had|finished|took|did|went|was|were|got|yesterday|last (?:week|night|month))\b",
                              re.IGNORECASE)
TODAYS_NEWS = re.compile(r"\b(?:news|headlines)\b(?!paper)", re.IGNORECASE)
GAME_WORDS = re.compile(r"\b(?:story|joke|riddle|fun fact|game|poem)\b", re.IGNORECASE)
GIVE_UP = re.compile(r"\b(?:give up|i don'?t know|idk|no idea|tell me|skip|dunno|no clue)\b", re.IGNORECASE)

# Where a message can be cut into separate parts:
# "im good what should we talk about" -> "im good" + "what should we talk about"
CLAUSE_BREAK = re.compile(
    r"[.!?;,]+\s*"                                           # punctuation
    r"|\s+(?:but|and|also|plus|anyway)\s+"                    # joining words ("so" left out: "so tired")
    r"|\s+(?=(?:what|how|who|where|when|why)\b)",            # a new question starts
    re.IGNORECASE)
# Small reactions that don't need their own answer in a two-part message
MINOR_INTENTS = {"yes", "no", "acknowledge"}

# Answers to a yes/no question, judged by how they START:
# "yes because you keep asking", "kind of yes", "nah I'm good"
YES_START = re.compile(r"^(?:yes|yeah|yea|yep|yup|ya|sure|ok|okay|of course|definitely|absolutely|totally|for sure"
                       r"|(?:hell|heck) (?:yeah|yes)|obviously|100%|why not|go ahead|please)\b", re.IGNORECASE)
NO_START = re.compile(r"^(?:no|nope|nah|not really|not now|never|hell no)\b", re.IGNORECASE)
# Half a yes: "kind of", "i guess", "a little". Good enough for "want another joke?",
# NOT good enough to learn from ("did you mean X?" -> "kind of" is not a lesson)
PARTLY_START = re.compile(r"^(?:kind of|kinda|sort of|sorta|i guess|i think so|maybe|a (?:little|bit)|"
                          r"a little bit|somewhat|partly|half)\b", re.IGNORECASE)
# A yes/no question at the end of her reply: "Are you into tech stuff?", "Been doing any tech lately?"
YESNO_QUESTION = re.compile(r"(?:^|[.!?]\s+)(?:are|do|did|have|has|is|was|were|would|could|can|will|ever|been|any|"
                            r"you|got|wanna|want|ready)\b[^.!?]*\?\s*$", re.IGNORECASE)
# What to call a topic when she follows up on your answer ("What do you like most about tech?")
TOPIC_NOUNS = {"tech": "tech", "coding_ai": "coding and AI", "sports": "sports", "music": "music",
               "video_games": "video games", "movies_tv": "movies and shows", "pets": "animals", "travel": "traveling",
               "books": "books", "cooking": "cooking", "art": "art", "cars": "cars", "school_life": "school",
               "food": "food"}
TECH_NOUNS = {"tech", "coding and AI", "coding", "programming", "ai", "computers", "technology", "python", "gaming"}
# "no, i'm saying i like your vibe" -> "i like your vibe"
CORRECTION = re.compile(
    r"^(?:no|nope|nah)\b[\s,.!]*(?:(?:i'?m|im|i\s+am|i\s+was)\s+saying|i\s+said|i\s+mean|i\s+meant|what\s+i\s+mean\s+is"
    r"|i'?m\s+talking\s+about)?"
    r"[\s,:]*(.+)$", re.IGNORECASE)


@dataclass
class Reply:
    text: str              # what Eidith says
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
        self.pending = None       # question Eidith just asked and is waiting on, if any
        self.turn = 0             # how many messages so far
        self.last_asked_turn = -100   # when Eidith last asked "did you mean...?"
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
        """Should Eidith act on the classifier's guess? Very sure: yes. Fairly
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
        text = language.normalize(text)        # "wyd" -> "what are you doing", "sooo" -> "so"
        self.typed = text                      # as typed (for facts people teach her: "zorb city" stays)
        text = self._spelling(text)            # "artificial intelegince" -> "artificial intelligence"
        whole = language.normalize(full[:4000])   # the whole message, for the safety checks
        if CRISIS.search(original) or CRISIS.search(text) or CRISIS.search(full) or CRISIS.search(whole):
            # Safety first: never a joke, never "did you mean", never a guess
            self.pending = None
            reply = self._run_intent("crisis", text, 1.0, source="safety")
            self.context.mentions["crisis"] = self.turn       # gentle for the next messages (_sad_moment)
        elif HARMFUL_REQUEST.search(original) or HARMFUL_REQUEST.search(text) or HARMFUL_REQUEST.search(whole):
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
        if self.user and reply.source != "safety" and reply.intent != "forget_me":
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
        self._log_chat(f"you: {original}\n    eidith: {reply.text}   [{reply.intent} {reply.source}]")
        # Context for the next message: which intents does this reply make likely?
        last_intent = reply.intent.split(" + ")[-1]
        self.expected = set(self.intents.get(last_intent, {}).get("expect_next", []))
        # Conversations tend to stay on topic: "i have an exam" -> "wish me luck"
        if self.context.topic in LIFE_TOPICS:
            self.expected.add(self.context.topic)
        return reply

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

        # 1. Eidith asked something last turn: is this the answer?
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
                and len(strip_fillers(text).split()) >= 3 and not (pending and pending.get("type") in ("riddle", "quiz")) \
                and not CRISIS.search(text):
            return Reply(self._react(text, "negative"), intent, confidence, "reaction")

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

        # 1. Eidith asked something last turn: is this the answer?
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
        reply = self._conversation_moves(text, intent, confidence, sure)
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
        if understanding.grief(text):
            self.context.mentions["grief"] = self.turn
            return Reply(self.say_line("grief") + " " + self.say_line("grief_ask"), "grief", 1.0, "understanding")
        if self.turn - self.context.mentions.get("grief", -99) <= 4 and not looks_like_question(text):
            if intent == "thanks":
                return Reply(self.say_line("grief_thanks"), "thanks", 1.0, "understanding")
            if intent not in ENDS_CONVERSATION:      # "he was really kind": a memory, never "That's great!"
                return Reply(self.say_line("grief_follow"), "grief", 1.0, "understanding")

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
            return self._run_intent("math", f"what is {number} {more_math.group(1)} {more_math.group(2)}", 1.0)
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
        if last_intent == "riddle" and RIDDLE_DOUBT.search(text) and (not pending or pending.get("type") == "follow_up"):
            return Reply(self.say_line("riddle_explain"), "riddle", 1.0, "understanding")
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
            count = len(self.memory.people)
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
        if ITS_YOU.match(text) and re.search(r"\bproject|what are you (?:working|building)|what kind of", her_last or "", re.IGNORECASE):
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
            return self._quick("robots_feel", "feelings_robot")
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
        """Handle the answer to a question Eidith asked. Returns None if the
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
                    or WHAT_ABOUT.match(answer) or NOT_AN_ANSWER.match(answer) or WILL_TRY.match(answer) \
                    or re.match(r"^\W*(?:ok(?:ay)?\s+)?(?:i'?ll|ill|i will) (?:work on|think about|try|do|look into)\b", answer, re.IGNORECASE):
                return None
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
        Eidith guessed wrong, and the person corrected her in the same breath:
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
        if understood and similarity >= config.CORRECTION_SIMILARITY:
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
        Eidith can't check whether they're true. A REPLY someone taught her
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
            return self.say_line("name_missing")
        if self.user and name.lower() == self.user["name"].lower():
            return self.say_line("name_same")
        # "im jack" -> "no my name is mohammed" right after meeting: she misheard. The
        # brand-new "Jack" she just made is removed instead of staying in her memory forever.
        if self.user and self.user.get("times_talked") == 1 and self.turn - self.session_turn <= 2:
            self._chat_log_file().unlink(missing_ok=True)
            self.memory.forget(self.user["name"])
            self.user = None
            self.start_session(name)
            return self.say_line("name_misheard")
        # A different name means a different person is talking now
        return self.start_session(name)

    def _handle_mood(self, text, tag):
        match = MOOD_PATTERN.search(text)
        default = "good" if tag == "mood_good" else "down"
        mood = match.group(1).lower() if match else default
        self.user["last_mood"] = mood
        self.user["last_mood_type"] = "good" if tag == "mood_good" else "bad"
        self.memory.save()
        return self._pick("intent:" + tag, self.intents[tag]["replies"], mood=mood)

    def _handle_favorite(self, text, tag):
        match = FAVORITE_PATTERN.search(text)
        if not match:
            return self.say_line("favorite_missing")
        thing = match.group(1).lower().replace("colour", "color")
        value = clean(match.group(2))
        self.user["facts"]["favorite " + thing] = value
        self.memory.save()
        return self._pick("intent:favorite", self.intents[tag]["replies"], thing=thing, value=value)

    def _handle_hobby(self, text, tag):
        match = HOBBY_PATTERN.search(text)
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
        """'What's your favorite color?' -> look up Eidith's own favorite."""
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
        """How well a human reply fits the message, says Eidith's own GPT (None = no GPT).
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
        """Save sentences Eidith didn't understand, so you can add them to intents.json."""
        config.UNKNOWN_LOG.parent.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(config.UNKNOWN_LOG, "a", encoding="utf-8") as f:
            f.write(f"{stamp}\t{confidence:.2f}\t{guess}\t{text}\n")


class SafeValues(dict):
    """If a reply uses a {placeholder} we don't have, leave it as-is instead of crashing."""
    def __missing__(self, key):
        return "{" + key + "}"


def clean(value, max_chars=40):
    """Tidy up text we copied from the user: trim spaces, end punctuation,
    and a leading 'a/an/the' ("a bmw" -> "bmw"). Short values like a favorite
    food are capped at 40 characters; taught answers pass a bigger limit."""
    value = re.sub(r"^(?:a|an|the)\s+", "", value.strip(), flags=re.IGNORECASE)
    return value.strip(" .!?,")[:max_chars]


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
