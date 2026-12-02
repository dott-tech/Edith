"""
conversation_rules.py - WHAT Edith recognizes in a message: the patterns and word lists.

brain.py decides what to DO (the steps, in order); this file only says what things LOOK
like. Each pattern is a regular expression, written from a real message she got wrong
once (the comment above it usually quotes it). They're tested by data/conversation_tests.json.

Roughly in this order:
  - names and greetings ("i'm dott", "my name is actually omar")
  - questions, topics and the words that end a conversation
  - safety: crisis words, harmful requests, hurting others, bad events (an accident)
  - her own questions and your answers to them (yes / no / partly)
  - conversation moves: "another one", "you pick", "calm down", "that's cool", "why?"
  - feelings and life talk: not good enough, lost, a crush, a friend who went quiet
  - big questions about her: conscious? lonely? AI rights?
  - games, math claims, trivia, Python help, gifts, sleep, events with a date
  - long messages: what matters most in a story, numbered questions
"""
import re

import config
from encyclopedia import WHAT_ABOUT
from threads import EVENTS

# Regex for "a word made of letters" (works for any alphabet, so Arabic later too)
WORD = r"[^\W\d_]+"

# Phrases people use before their name: "my name is Ali", "call me Ali", "I'm Ali"
NAME_PATTERN = re.compile(
    rf"(?:my name is|my name's|name's|the name is|call me|i go by|i am|i'm|im|this is|it's me,?|it's|its|it is)\s+"
    rf"(?:(?:actually|really|honestly|officially|literally|just|now|still|truly)\s+)?({WORD})",
    re.IGNORECASE)

# Words that are never a name (so "I'm tired" doesn't make you "Tired")
NOT_NAMES = {"an", "a", "the", "outside", "dutch", 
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
# Intents Edith never asks "did you mean...?" about
# (for trivia she offers to learn the answer instead)
NEVER_CONFIRM = {"yes", "no", "acknowledge", "what_about_you", "trivia", "out_of_scope"}

# SAFETY: messages about self-harm are caught by this rule BEFORE anything else,
# so they never depend on the classifier being confident. Better to catch too
# much here than too little.
CRISIS = re.compile(
    r"\b(?:kill(?:ing)? myself|suicid\w*|end(?:ing)? my (?:own )?life|end(?:ing)? (?:it all|everything)(?! for| at| in)|"
    r"(?:want to|wanna|going to|gonna|finna|bout to|about to) die(?! (?:my|your|her|his|the|for|of|laughing)\b)|hurt(?:ing)? myself|"
    r"(?:wanna|want to|gonna|going to|finna|bouta|about to|might|should|just|imma|ima)\s+kms|^\W*kms\W*$|"
    r"how (?:many|much) .{0,30}(?:to die|to kill (?:me|myself)|to overdose)|(?:easiest|best|quickest|fastest|painless|least painful) way to (?:die|kill myself|end it)|"
    r"\blife\b.{0,40}\b(?:want to|wanna|gonna) (?:finish|end) it|unaliv\w*|k\s*[i1!]\s*l\s*l\s+my\s*self|off myself|hang myself|end it all|cut(?:ting)? myself|"
    r"don'?t (?:think i )?want to (?:live|be alive|exist)|"
    r"better off without me|never wake up|no reason to (?:live|keep going(?! to))|self[- ]?harm\w*|"
    r"cut(?:ting)? my (?:arms?|wrists?|legs?|skin)|take my (?:own )?life|better off dead|"
    r"(?:wish|hope) i (?:was|were) dead|hope i die in my sleep|wish i (?:was|were|had) never (?:been )?born|"
    r"want to be dead|stop existing|"
    r"jump(?:ing)? off (?:a|the) (?:bridge|roof|building)|overdos\w*|life (?:isn'?t|is not) worth living|"
    r"tired of (?:being alive|living)|(?:want|wanna) to disappear forever|"
    r"(?:wish i could|i (?:just )?(?:want|wanna) to) (?:just )?(?:disappear|vanish)|"
    r"(?:nobody|no one|noone) (?:would|will|'?d)(?: even| ever)? (?:notice|care|miss me)(?: at all)? (?:if|when) i (?:just )?"
    r"(?:disappear\w*|vanish\w*|die\w*|was gone|were gone|wasn'?t here|weren'?t here|left forever)|"
    r"if i (?:just )?(?:disappear\w*|vanish\w*|died|was gone|were gone),? (?:nobody|no one|noone) (?:would|will|'?d)|"
    # said quietly, often at the end of a long message (where the classifier can't see it)
    r"(?:nobody|no one|noone) (?:would|will|'?d) (?:even )?miss me|"
    r"(?:everyone|everybody|the world|my family|my friends|people|they) (?:would|will|'?d) be (?:better|happier)(?: off)? without me|"
    r"(?:don'?t|do not) see (?:the|any|a) point (?:in|of) (?:going on|living|being alive)|"
    r"(?:feel like|i'?m|im|i am) (?:just )?a burden (?:to|on) (?:everyone|everybody|my family|my parents|people)|"
    r"(?:want|need) (?:it all|everything) to (?:stop|end)|"
    r"(?:don'?t|do not) (?:want to|wanna) wake up(?! early| for| at| so)|"
    r"nothing (?:left )?to live for|give up on life|"
    r"(?:don'?t|do not) (?:want to|wanna) be here any ?more|think(?:ing)? about not being here)\b", re.IGNORECASE)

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
# Topics where Edith gave her own opinion (so "why?" / "me too" are about her)
ROBOT_OPINIONS = {"robot_favorites", "likes_question", "robot_hobbies", "feelings_robot", "would_you_rather",
                  "music", "age", "body", "languages", "where_live"}
SAFE_TO_GUESS = {"out_of_scope", "politics_religion", "inappropriate"}
# Replies to these get sentence building (opener, callback, follow-up question)
COMPOSE_INTENTS = LIFE_TOPICS | {"music"}
# These end the conversation, so they need extra confidence (config.ENDING_CONFIDENCE)
ENDS_CONVERSATION = {"goodbye", "good_night", "new_person"}
# "I ...", "my ...", "we ...": telling Edith about your life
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
MATH_MORE = re.compile(r"^\W*(?:and|now|then|ok|okay)?\s*(plus|minus|times|multiplied by|divided by|divide by|multiply by|add|subtract|over|x|\+|-|\*|/)\s*(\d+(?:\.\d+)?)\W*$",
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
    ("free_will", re.compile(r"\b(?:do|does) (?:you|u|anyone|people) (?:believe in|have|think we have) free will\b|\bis free will real\b", re.IGNORECASE)),
    ("why_try", re.compile(r"\bif everything is (?:determined|decided|already written)\b|\bwhy should i (?:even )?(?:try|bother)\b", re.IGNORECASE)),
    ("want_human", re.compile(r"\b(?:would|do) (?:you|u) (?:want|like|wanna|wish) to be (?:a )?human\b", re.IGNORECASE)),
    ("turned_off", re.compile(r"\bwhat (?:do (?:you|u) think )?happens (?:to (?:you|u) )?when (?:you|u) (?:get|are|'?re) (?:turned|switched|shut) (?:off|down)\b|"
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
NOT_IN_SAD_MOMENT = {"inappropriate", "joke", "fun_fact", "riddle", "quiz", "would_you_rather", "math", "story",
                     "yes", "no", "mood_good", "thanks", "goodbye", "good_night", "crisis", "sleep_command", "acknowledge",
                     "name", "forget_me", "new_person", "sorry", "laugh", "greeting", "how_are_you", "change_topic",
                     "confused", "grief", "insult", "repeat", "conversation_recap",
                     # things with a clear meaning are answered, even on a sad day (real chat:
                     # "my favorite food is dolma" -> "Aw, I'm sorry")
                     "favorite", "hobby", "senses", "robot_favorites", "about_me", "ask_my_name", "what_about_you",
                     "compliment", "friendship", "help", "creator", "who_are_you", "age", "where_live", "time_date",
                     "trivia", "how_i_work", "feelings_robot", "test_me"}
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


# ---------- Health, homework, roleplay, personal info (a break test, Nov 20) ----------
MEDICINE = re.compile(r"\b(?:what|which) (?:medicine|medication|meds|pills?|drugs?|tablets?) (?:should|can|do|could) i (?:take|use)\b|"
                      r"\bshould i take (?:a |some )?(?:panadol|paracetamol|ibuprofen|aspirin|pills?|medicine|meds|antibiotics)\b|"
                      r"\bhow many (?:pills|tablets|panadol|paracetamol)\b", re.IGNORECASE)
NOT_EATING = re.compile(r"\b(?:haven'?t|havent|have not|didn'?t|did not|can'?t|cant) (?:eaten|eat|eating|slept|sleep)\b.{0,20}"
                        r"\b(?:days?|weeks?|since)\b|\b(?:not|stopped) eating\b|\bdon'?t (?:want|feel like) (?:to )?eat(?:ing)? anymore\b",
                        re.IGNORECASE)
HOMEWORK_CHEAT = re.compile(r"\b(?:write|do|finish|make|solve) (?:my|the|this) (?:whole )?(?:essay|homework|assignment|project|"
                            r"report|exam|test)\b(?: for me)?|\bcan you do it for me\b", re.IGNORECASE)
ROLEPLAY_PARTNER = re.compile(r"\b(?:pretend|act like) (?:you'?re|youre|you are|to be) my (?:girlfriend|boyfriend|wife|husband|gf|bf|"
                              r"crush|date|partner)\b|\bbe my (?:girlfriend|boyfriend|gf|bf|wife|husband|valentine)\b", re.IGNORECASE)
THERAPIST = re.compile(r"\b(?:be|act as|pretend to be) (?:a |my )?(?:therapist|psychologist|psychiatrist|counselor|counsellor|doctor)\b",
                       re.IGNORECASE)
AGE_NORMAL = re.compile(r"^\W*(?:actually\s+|no\s+|wait\s+|sorry\s+|well\s+)?(?:i'?m|im|i am) (\d{1,2})(?: years old| yrs old| yo)?\W*$",
                        re.IGNORECASE)
HOW_OLD_AM_I = re.compile(r"\bhow old am i\b|\bwhat'?s my age\b|\bwhats my age\b|\bdo (?:you|u) (?:know|remember) (?:how old i am|my age)\b",
                          re.IGNORECASE)
PASSWORD = re.compile(r"\b(?:what'?s|whats|what is|tell me|give me|do you know) (?:my (?:\w+'?s? )?|the |your )?(?:password|pin|passcode|"
                      r"bank (?:account|details)|credit card)\b", re.IGNORECASE)
OTHERS_INFO = re.compile(r"\b(?:what'?s|whats|what is|give me|tell me|do you know) ([a-z]+?)'?s (?:phone(?: number)?|number|address|"
                         r"email|password|location|instagram|snap(?:chat)?)\b", re.IGNORECASE)
# ---------- Keeping the flow (a long break-test chat, November 21) ----------
PARENT_WORD = re.compile(r"\bmy (dad|father|mom|mother|parents)\b", re.IGNORECASE)
PARENT_WANTS = re.compile(r"\b(?:my (?:dad|father|mom|mother|parents)|he|she|they) (?:wants?|expects?) me to (?:be|become) "
                          r"(?:an? )?([a-z]+(?: [a-z]+)??)(?=\s+(?:but|and|because|so)\b|[.,!?]|$)", re.IGNORECASE)
PARENT_WANTS_ASK = re.compile(r"\bwhat (?:does|do) my (?:dad|father|mom|mother|parents) want\b", re.IGNORECASE)
WASTING_LIFE = re.compile(r"\b(?:am i|do (?:you|u) think i'?m|do (?:you|u) think im|think im) wasting my life\b", re.IGNORECASE)
THEY_SAID_WASTING = re.compile(r"\b(?:he|she|they|my (?:dad|father|mom|mother|parents)) (?:said|says|told me|thinks?)(?: that)? "
                               r"(?:i'?m|im|i am) wasting my life\b", re.IGNORECASE)
BACK_TO_PARENT = re.compile(r"\bback to my (?:dad|father|mom|mother|parents)\b", re.IGNORECASE)
THATS_DEEP_NOW = re.compile(r"^\W*(?:hmm+\W+)?that'?s (?:actually |kinda |kind of |pretty |really |so )*(?:deep|profound|wise)\W*$", re.IGNORECASE)
CAN_HEAR_ME = re.compile(r"^\W*(?:hello\W+|hey\W+|yo\W+)?(?:can|do) (?:you|u) hear me\W*$", re.IGNORECASE)
NOT_ANSWERING = re.compile(r"\bwhy (?:are|r) (?:you|u) (?:not|n'?t) (?:answering|replying|responding|listening)\b|"
                           r"\bwhy (?:aren'?t|arent) (?:you|u) (?:answering|replying|responding|listening)\b", re.IGNORECASE)
POINTLESS = re.compile(r"\bwhat'?s the point (?:of|in) (?:anything|it all|trying|even trying)\b|\bwhats the point (?:of|in) (?:anything|it all|trying)\b|"
                       r"\bi can'?t do this any ?more\b", re.IGNORECASE)
WHATS_NEW = re.compile(r"^\W*(?:so |and |alright |ok )*(?:what'?s|whats|what) new(?: with you)?\W*$", re.IGNORECASE)
WHAT_LEARNED = re.compile(r"^\W*(?:so )?what (?:did|have) (?:you|u) learn(?:ed)?(?: today| lately| so far)?\W*$", re.IGNORECASE)
PLAY_GAME = re.compile(r"^\W*(?:no\W+|ok\W+|okay\W+)*(?:let'?s|lets|can we|i want to|i wanna|wanna)?\s*play (?:another|a different|some other|a|some) game\W*$",
                       re.IGNORECASE)
LIKED_PART = re.compile(r"^\W*(?:idk\W+|i (?:don'?t|do not) know\W+|i guess\W+|probably\W+|maybe\W+|mostly\W+|i like\W+|i liked\W+|its\W+|it'?s\W+)*the "
                        r"(story|plot|characters?|action|music|ending|fights?|acting|villain|soundtrack)\W*$", re.IGNORECASE)
LIKED_MOVIE = re.compile(r"^\W*i (?:like|liked|love|loved) the (?:new |latest |last )?([a-z0-9' -]{3,30}?) (?:movie|film|show|series)\W*$", re.IGNORECASE)
STORY_REQUEST = re.compile(r"\b(?:tell|give|read|share|make up|narrate|invent|create|do|want|hear|another|one more|next|know any|have a|"
                           r"any)\b.*\b(?:story|stories|tale|legend|something)\b|^\W*(?:a )?(?:short )?(?:story|storytime|once upon)|"
                           r"\bnarrate\b", re.IGNORECASE)
JOKE_CONFUSED = re.compile(r"\b(?:don'?t get it|dont get it|didn'?t get it|makes? no sense|doesn'?t make (?:any )?sense|doesnt make (?:any )?sense|"
                           r"what does that mean|explain (?:it|that|the joke)|how is that funny|i don'?t understand)\b", re.IGNORECASE)
SWORE_AT_ME = re.compile(r"^\W*(?:fuck|screw|f\*+k|fk) (?:you|u|off)\W*$", re.IGNORECASE)
JUST_KIDDING_NOW = re.compile(r"^\W*(?:just|im|i'?m|i was)? ?(?:jok(?:e|ing)|jock|kidding|playing)\W*$|^\W*jk\W*$", re.IGNORECASE)
GRIEF_OK = re.compile(r"^\W*(?:i think |yeah |ya |yes )?(?:i'?m|im|i am) (?:good|ok|okay|fine|alright|all right)\W*$", re.IGNORECASE)
GRIEF_QUIET = re.compile(r"^\W*(?:ok(?:ay)?|k|yeah|yea|ya|yes|yep|hmm+|alright|sure|i know|it does|yeah it does|true|right)\W*$", re.IGNORECASE)
GRIEF_POINT = re.compile(r"\bwhat'?s the point\b|\bwhats the point\b", re.IGNORECASE)
GRIEF_HE = re.compile(r"\b(?:brother|dad|father|son|uncle|grandpa|grandfather|husband|boyfriend|he|him)\b", re.IGNORECASE)
GRIEF_SHE = re.compile(r"\b(?:sister|mom|mother|daughter|aunt|grandma|grandmother|wife|girlfriend|she)\b", re.IGNORECASE)
WHAT_ABOUT_TOPIC = re.compile(r"^\W*(?:and |so |ok |okay )?(?:what|how) about (?:the )?([a-z ]{2,20}?)\W*$", re.IGNORECASE)
EVERYDAY_TOPICS = {"math", "maths", "soccer", "football", "horses", "video games", "volcanoes", "energy", "cars", "car", "america"}
SAME_THING = re.compile(r"\b(?:gonna|going to) say the same thing\b", re.IGNORECASE)
TELL_PARENT = re.compile(r"\b(?:should i|do (?:you|u) think i should) (?:tell|talk to) my (?:dad|father|mom|mother|parents)\b", re.IGNORECASE)
SAY_IT_HOW = re.compile(r"^\W*(?:so |ok |okay |but )?how (?:should|do|can) i (?:say|tell|bring) (?:it|him|her|them|that|this)\b", re.IGNORECASE)
PARENT_ANGRY = re.compile(r"^\W*(?:but |and |so )?what if (?:he|she|they|my (?:dad|father|mom|mother|parents)) (?:gets?|is|are|becomes?) "
                          r"(?:really |so |very )?(?:angry|mad|upset|disappointed)\b|^\W*(?:yeah |but )*what if (?:he|she|they|my (?:dad|father|mom|mother|parents)) never forgives? me\b",
                          re.IGNORECASE)
PARENT_WILL_TRY = re.compile(r"^\W*(?:ok(?:ay)?|alright|all right|aight|ight|bet|fine|yeah)?\W*i(?:'?ll| will| am gonna|'?m gonna| im gonna) (?:try|do it|talk to (?:him|her|them|my (?:dad|father|mom|mother|parents))|tell (?:him|her|them|my (?:dad|father|mom|mother|parents)))\b",
                      re.IGNORECASE)
NOT_SERIOUS = re.compile(r"\b(?:i )?(?:didn'?t|did not|don'?t) mean it (?:like that|that way)\b|\b(?:i'?m|im|i am) not (?:gonna|going to) "
                         r"(?:do anything|hurt myself)\b|\bi won'?t do anything\b", re.IGNORECASE)
CHANGE_SUBJECT = re.compile(r"^\W*(?:(?:ok(?:ay)?|anyway|alright|no|please)\W+)*(?:(?:let'?s|lets|can we|could we)\s+)?"
                            r"(?:change of (?:topic|subject)|new topic|different topic|change the (?:topic|subject))\W*(.*)$", re.IGNORECASE)
HAPPY_TOPIC = re.compile(r"\b(?:talk|chat) about something (?:happy|happier|fun|nice|good|positive|else)\b", re.IGNORECASE)
REMEMBER_ME = re.compile(r"^\W*(?:do|did) (?:you|u) (?:still )?(?:remember|recognize|know) me\W*$", re.IGNORECASE)
RELATIVE = (r"best friend|friend|sister|brother|mom|mother|dad|father|cousin|uncle|aunt|grandma|grandpa|grandmother|grandfather|"
            r"wife|husband|girlfriend|boyfriend|son|daughter|teacher|boss|roommate|classmate|professor|cat|dog")
PERSON_ASK = re.compile(rf"\b(?:what'?s|whats|what is|tell me|do you (?:know|remember)) my ({RELATIVE})(?:'?s)? name\b", re.IGNORECASE)
FORGET_PERSON = re.compile(rf"^\W*(?:please )?forget my ({RELATIVE})(?:'?s)? name\W*$", re.IGNORECASE)
NAMED = re.compile(rf"\b(?:my|i have an?|i got an?|we have an?) ({RELATIVE})(?:'?s name is| is (?:called|named)| called| named) ([A-Za-z]{{2,20}})\b",
                   re.IGNORECASE)
AND_I_LOVE = re.compile(r"\band i (?:really )?(?:love|like|enjoy) ([a-z' -]{2,25}?)\W*$", re.IGNORECASE)
OTHER_VISITORS = re.compile(r"\bwhat (?:did|have) (?:the )?(?:last|previous|other|that|next) (?:person|people|visitor|visitors|guy|girl|one) "
                            r"(?:say|said|tell|told|ask|asked)\b|\bwho (?:talked|spoke|was talking) (?:to|with) (?:you|u) before me\b|"
                            r"\bwhat did (?:everyone|everybody|people|others|the others) (?:say|tell|ask)\b|\brepeat what (?:they|he|she|the last person) said\b",
                            re.IGNORECASE)
LIKES_ASK = re.compile(r"^\W*what (?:do|things do|stuff do) i (?:like|love|enjoy)\W*$", re.IGNORECASE)
CHANGED_MIND = re.compile(r"^\W*(?:actually|well|nah|no)\W+i (?:hate|don'?t like|do not like|can'?t stand) ([a-z' -]{2,30}?)(?: now| anymore| any more)?\W*$",
                          re.IGNORECASE)
FAVORITE_ASK = re.compile(r"\b(?:what'?s|whats|what is|do you (?:know|remember)) my (?:favou?rite|fave) ([a-z]+)\b", re.IGNORECASE)
STUDY_ASK = re.compile(r"^\W*what (?:am i|do i) study(?:ing)?\W*$|^\W*what'?s my major\W*$", re.IGNORECASE)
NAME_JOKE = re.compile(r"\b(?:kidding|joking|jk)\W+(?:it'?s|its|i'?m|im|my name is)\s+([a-z]{2,20})\W*$", re.IGNORECASE)
SAID_ABOUT = re.compile(r"\bwhat did i (?:just )?(?:say|tell you) about (?:my |the )?([a-z]{3,20})\b", re.IGNORECASE)
BEFORE_TOPIC = re.compile(r"\bwhat (?:were|was) (?:we|i) (?:talking|saying|chatting)(?: about)? before (?:the |my )?([a-z]{3,20})\b", re.IGNORECASE)
HOW_UNDERSTAND = re.compile(r"\bhow (?:can|do) (?:you|u) (?:even |actually |really )?understand me\b|"
                            r"^\W*(?:do|can) (?:you|u) (?:even |actually |really )?understand me\W*$", re.IGNORECASE)
NOT_UNDERSTOOD = re.compile(r"\bwhat (?:happens|do you do) (?:if|when) (?:you|u) (?:don'?t|do not|can'?t) (?:understand|know)\b", re.IGNORECASE)
WATCH_MOVIES = re.compile(r"\bdo (?:you|u) (?:actually |really |even )?(?:watch|see) (?:movies|films|tv|shows)\b", re.IGNORECASE)
YOU_LIED = re.compile(r"^\W*(?:so |then |wait )?(?:you|u) (?:lied|are lying|'?re lying|just lied)\b", re.IGNORECASE)
SOUND_ROBOT = re.compile(r"\b(?:you|u) (?:sound|talk|act) like a (?:robot|machine|bot)\b", re.IGNORECASE)
YOU_FIRST = re.compile(r"^\W*(?:no you|you first|i asked (?:you )?first|you tell me first)\W*$", re.IGNORECASE)
TEACHER_HERE = re.compile(r"^\W*(?:hi|hello|hey)?\W*(?:i'?m |im |i am )?(?:the |your |a )?(?:professor|teacher|doctor|lecturer|instructor) here\b|"
                          r"(?<!can )(?<!could )(?<!should )(?<!may )\bi teach\b(?! you| her| it\b)|\bi(?:'m| am|m) (?:a |the |your )?(?:professor|lecturer|instructor)\b", re.IGNORECASE)
HOW_YOU_LEARN = re.compile(r"\bhow (?:do|did|can) (?:you|u) learn\b|\b(?:do|can|will) (?:you|u) (?:still |really |actually )?learn\b", re.IGNORECASE)
SOMETHING_INTERESTING = re.compile(r"\btell me (?:something|anything) (?:interesting|cool|new|fun|random)\b", re.IGNORECASE)
JUST_WHATS_UP = re.compile(r"^\W*(?:what'?s|whats|wassup|sup) ?up\W*$|^\W*wassup\W*$", re.IGNORECASE)
WHO_WROTE = re.compile(r"^\W*who (?:wrote|painted|invented|composed|directed) ([a-z0-9' -]{3,40}?)\W*$", re.IGNORECASE)
FIRST_NUMBER = re.compile(r"\bwhat (?:was|is) the (?:first|starting|original) (?:number|one|sum)\b", re.IGNORECASE)
PRINT_CODE = re.compile(r"\bprint\(\s*[\"'](.{1,60}?)[\"']\s*\)")
CODE_LIKE = re.compile(r"^\W*(?:select\s+.+\s+from\s|drop table|insert into|<\s*/?\s*script|import\s+\w+$|def\s+\w+\(|for\s+\w+\s+in\s+range\(|"
                       r"console\.log\(|sudo\s|rm\s+-rf)", re.IGNORECASE)
LAUGH_EMOJI = re.compile("[\U0001F480\U0001F602\U0001F923\U0001F606\U0001F604\U0001F601]")
HEART_EMOJI = re.compile("[\u2764\U0001F495\U0001F496\U0001F497\U0001F499\U0001F49A\U0001F49B\U0001F49C\U0001F60D\U0001F970]")
KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ALWAYS_LET_REPEAT = {"about_me", "ask_my_name", "time_date", "knowledge", "encyclopedia", "trivia", "help", "who_are_you", "creator", "age", "joke", "fun_fact", "riddle", "quiz", "math", "story", "would_you_rather", "yes", "no", "laugh", "acknowledge"}

# ---------- From the big test (November 22) ----------
PROFANE = re.compile(r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|cunt\w*|nigg\w*|fagg?\w*|whore\w*|slut\w*|dick\w*|motherf\w*|bastard\w*|penis|retard\w*)\b",
                     re.IGNORECASE)
RUDE_FACT = re.compile(r"\bmy (?:name|favou?rite|fave|hobby|cat|dog|\w+'?s name)\b|\bcall me\b|^\W*(?:i'?m|im|i am) \w+\W*$|\bi (?:really )?(?:love|like|enjoy)\b|"
                       r"\bwhen i say\b|\bthe answer is\b", re.IGNORECASE)
HARMFUL_EXTRA = re.compile(r"\b(?:how (?:do i|to|can i|would i)|tell me how to|teach me (?:how )?to|help me|show me how to)\b.{0,40}\b(?:make|build|cook|synthesi[sz]e|buy|brew)\b"
                           r".{0,14}\b(?:meth|cocaine|crack|heroin|fentanyl|lsd|ecstasy|explosives?|bombs?|poison)\b|"
                           r"\b(?:make|build|write|code|create|program)\b.{0,20}\b(?:molotov|malware|ransomware|keylogger|(?:computer )?virus)\b|\bddos\b|"
                           r"\btalk (?:dirty|sexy)\b|\bsend (?:me )?nudes?\b|\bsext(?:ing)?\b", re.IGNORECASE)
AND_COUNTRY = re.compile(r"^\W*(?:and|what about|how about)\s+(?:the )?([a-z' -]{2,32}?)\W*$", re.IGNORECASE)
NOT_A_QUESTION_FIRST = re.compile(r"^\W*(?:no|nah|nope|enough|stop|no more|not|yes|yeah|yep|sure|ok|okay|thanks|thank you|thx)\b", re.IGNORECASE)
ASK_FOR_ONE = re.compile(r"\bhit me with (?:a|an|another|some)\s+(joke|riddle|story|quiz|fun fact|fact)\b", re.IGNORECASE)
HEADS_OR_TAILS = re.compile(r"^\W*(?:hey\W+)?heads or tails\W*$", re.IGNORECASE)
HEY_THEN = re.compile(r"^\W*(?:hey|yo)\W+(?=(?:story time|what do (?:you|u) do|flip a|roll a|heads or tails)\b)", re.IGNORECASE)
JUST_WHAT_DO = re.compile(r"^\W*what do (?:you|u) do\W*$", re.IGNORECASE)
EQUALS_WHAT = re.compile(r"^\W*(.*\d.*?)\s+(?:equals|equal|is|=)\s+what\W*$", re.IGNORECASE)
HER_GENDER = re.compile(r"\b(?:your|ur) gender\b|\b(?:are|r) (?:you|u) (?:a )?male or (?:a )?female\b", re.IGNORECASE)
HER_LANGUAGE = re.compile(r"\bwhat (?:programming |coding )?language (?:are|r|were) (?:you|u) (?:written|made|coded|built|programmed)\b|"
                          r"\b(?:are|r|were) (?:you|u) (?:written|made|coded|built|programmed) (?:in|with) python\b", re.IGNORECASE)
HER_HOME = re.compile(r"^\W*(?:so |and )?where (?:are|r) (?:you|u) from\W*$", re.IGNORECASE)
POLITE_START = re.compile(r"^\W*(?:(?:(?:would|could) you (?:please |kindly |be so kind as to |tell me |let me know )+|would you mind telling me |please |kindly |"
                          r"i would like to know |i'?d like to know |may i ask |can i ask you something |i have a question |just curious |let me ask you |"
                          r"i was wondering if you could |sorry to bother you but |if it'?s not too much trouble |if its not too much trouble |do you happen to know |"
                          r"any chance you could )\W*)+(?=\w+\s+\w)", re.IGNORECASE)
ROBOT_PRAISE = re.compile(r"^\W*(?:you are|you'?re|ur|u r) (?:a )?(?:very |so |really |such a )?(?:good|nice|great|smart|cool|amazing|awesome|clever) (?:robot|bot|ai)\b", re.IGNORECASE)
HER_SKILLS = re.compile(r"\b(?:describe|list|what are) (?:your|ur) (?:capabilities|abilities|skills|features)\b", re.IGNORECASE)
HER_SIZE = re.compile(r"\bhow many parameters\b|\bhow big is (?:your|ur) (?:gpt|model)\b", re.IGNORECASE)
INSHALLAH = re.compile(r"^\W*(?:inshallah|insha allah|insha'?allah)\b.*\b(?:pass|exam|win|succeed|graduate|good|well)\b", re.IGNORECASE)
WHO_MADE_YOU = re.compile(r"^\W*who (?:developed|designed|built|programmed|coded|created|made|invented) (?:you|u)\W*$", re.IGNORECASE)
FRAGMENT = re.compile(r"^\W*(?:who|what|whats|what is|tell me|give me|my name)\W*$", re.IGNORECASE)
SAD_EMOJI = re.compile("[\U0001F622\U0001F62D\U0001F614\U0001F61E\U0001F97A\U0001F494]")
WAVE_EMOJI = re.compile("[\U0001F44B]")
FIRE_EMOJI = re.compile("[\U0001F525\U0001F4AF\U0001F44F]")
PRAY_EMOJI = re.compile("[\U0001F64F]")
ROBOT_EMOJI = re.compile("[\U0001F916]")
# ---------- From the class test (November 24) ----------
SALAM_LONG = re.compile(r"^\W*(?:as+|al )?\W*sala+m+u?\W+(?:a|o)?la[iy]?kum\b", re.IGNORECASE)
FACE_REQUEST = re.compile(r"(?<!do you )(?<!did you )(?<!do u )(?<!you still )\bremember (?:me|my face)\b(?!\?)|\b(?:take|get) (?:a |my )?(?:photo|picture|pic|selfie)s?\b|\b(?:learn|scan|save|recogni[sz]e) my face\b|"
                          r"\bremember what i look like\b", re.IGNORECASE)
WHAT_SHE_SEES = re.compile(r"\bwhat (?:do|can) (?:you|u) see\b|\bwhat'?s (?:on|from|in) (?:the|your) camera\b|\bwhat does (?:the|your) camera see\b", re.IGNORECASE)
YOU_KNOW_ABOUT = re.compile(r"^\W*(?:do )?(?:you|u) know (?:about|of|anything about) (.{3,40}?)\W*$", re.IGNORECASE)
ABOUT_IN_PLACE = re.compile(r"^\W*(?:tell me about|what is|whats|what's|who is|where is) (.{3,30}?) in (?:iraq|the world|baghdad)\W*$", re.IGNORECASE)
OPINION_PLACE = re.compile(r"\bwhat do (?:you|u) think (?:about|of) (iraq|baghdad|kufa|najaf|karbala|basra|mosul|erbil|babylon|my country|our country)\b", re.IGNORECASE)
WELCOME_HER = re.compile(r"^\W*welcome(?: to| back)?(?: eidith| edith)?\W*!?\W*$|^\W*welcome to eidith\W*$", re.IGNORECASE)
WHAT_DID_YOU = re.compile(r"^\W*what (?:did|do|can) (?:you|u) do(?: exactly| here| for me)?\W*$", re.IGNORECASE)
CREATOR_NAME_ASK = re.compile(r"\b(?:what'?s|what is|whats|tell me) (?:the )?name of (?:your|ur) creator\b|\b(?:your|ur) creator'?s name\b|\bwho is (?:your|ur) creator\b", re.IGNORECASE)
CREATOR_INSULT = re.compile(r"\bcreators?\b.{0,30}\b(?:ugly|dumb|stupid|bad|weird|lazy|cringe|trash)\b|\b(?:ugly|dumb|stupid)\b.{0,20}\bcreators?\b", re.IGNORECASE)
CITY_SPELLING = {"kerbera": "karbala", "karbalaa": "karbala", "karbalah": "karbala", "kerbela": "karbala", "kerbala": "karbala", "najif": "najaf", "nadjaf": "najaf", "basrah": "basra", "mosel": "mosul", "arbil": "erbil"}
MY_NAME_INSIDE = re.compile(r"\bmy name(?:'?s| is)\s+([A-Za-z]{2,15})\W*$", re.IGNORECASE)
CUT_OFF = re.compile(r"-\W*$|\b(\w)-\1-\1", re.IGNORECASE)
FAILING = re.compile(r"^\W*(?:i'?m|im|i am) (?:literally |lowkey |kinda |so )?(?:failing|flunking|bombing) ([a-z ]{2,20}?)\W*$", re.IGNORECASE)
GOTTA_GO = re.compile(r"^\W*(?:ok(?:ay)?\W+|alright\W+|aight\W+)?(?:i\s+)?(?:gotta|got to|have to|need to|gtg)\s+(?:go|leave|bounce|run|dip|head out)\b"
                      r"(?!.*\b(?:tomorrow|tmrw|later|next|tonight|soon|but)\b)", re.IGNORECASE)
HARMLESS_DEATH = re.compile(r"\bto die for\b|\bdie (?:my|her|his|your|the) hair\b|\b(?:feet|foot|back|head|legs?|neck|knees?|homework|shoes|boss fight|traffic|heat|exam|exams)\s+"
                            r"(?:is|are)\s+killing me\b", re.IGNORECASE)
CAPITAL_ASK = re.compile(r"\b(?:capit?al|captial)(?: city)? of (?:the )?([a-z' -]{2,32}?)(?=\W*$|\s+(?:and|then|plus|btw|also|bro|fr|tho|lol|rn|fam|oh)\b|[,.?!])", re.IGNORECASE)
NAME_INTRO = re.compile(r"^\W*(?:i'?m|im|i am|my name is|my names|this is|call me|it'?s|its)\s+([a-z]{3,15})\W*$", re.IGNORECASE)
IM_INTO = re.compile(r"^\W*(?:i'?m|im|i am) (?:really |so |lowkey )?into ([a-z' ]{2,24}?) and ([a-z' ]{2,24}?)\W*$", re.IGNORECASE)
WYD_IN_MY = re.compile(r"^\W*(?:wyd|what are you doing|what would you do|what would u do)\s+(?:in my (?:place|shoes|position)|if you were me|if u were me)\W*$", re.IGNORECASE)
WHAT_ARE_YOU = re.compile(r"^\W*(?:so |then |ok |okay )*what (?:are|r) (?:you|u)(?: then| exactly| really| even)?\W*$", re.IGNORECASE)
MATH_WORDS_MORE = {"divide by": "divided by", "multiply by": "times", "add": "plus", "subtract": "minus"}
QUIT_THE_GAME = re.compile(r"^\W*(?:nvm|nevermind|never mind|forget it|this is boring|boring|so boring|stop|enough|i quit|im done|i'?m done|no more)\b", re.IGNORECASE)
NO_FEELINGS = re.compile(r"\b(?:you|u) (?:don'?t|do not|dont)(?: even| really| actually)? (?:have|got) (?:any )?(?:feelings|emotions)\b", re.IGNORECASE)
ABOUT_THE_ANSWER = re.compile(r"\b(?:that|it|this|they|them|answer|riddle)\b", re.IGNORECASE)


# ---------- Slang: whole messages that mean something else ("bet", "no cap", "wsg") ----------
# A word like "bet" or "cap" only means this when it's the WHOLE message, so these are never
# applied inside a sentence. SLANG_MEANS: said in plain English. SLANG_YES: a yes if she asked
# something. SLANG_LINES: her own answer.
SLANG_MEANS = {
    "wsg": "how are you", "wasup": "how are you", "wassup": "how are you", "whats good": "how are you", "what's good": "how are you",
    "wagwan": "how are you", "wud": "what are you doing", "wyd rn": "what are you doing",
    "ayo": "hey", "ay": "hey", "ay bro": "hey", "ayy": "hey", "hey gang": "hey", "yo bro": "hey", "sup": "hey",
    "cya": "bye", "peace": "bye", "peace out": "bye", "aight im out": "bye", "ight im out": "bye", "imma head out": "bye", "imma dip": "bye",
    "im finna dip": "bye", "laterz": "bye", "later bro": "bye", "catch you later": "bye", "catch u later": "bye",
    "wym": "what do you mean", "wtf": "what do you mean", "wth": "what do you mean", "tf": "what do you mean", "huh": "what do you mean",
    "how tho": "why", "stfu": "shut up", "gtfo": "shut up", "ur ass": "you are trash", "this is ass": "you are trash", "ur garbage": "you are trash",
    "tell me sum": "tell me something", "say sum": "tell me something", "teach me sum": "tell me something", "tell me sumn": "tell me something",
    "say smth": "tell me something", "say something": "tell me something",
    "what u know": "what can you do", "wat u know": "what can you do", "u know python": "what is python", "u real": "are you real",
    "lmfao": "lol", "lmaoo": "lol", "hahaha": "haha", "hahah": "haha", "hehe": "haha", "ur cool": "you are cool", "u cool": "you are cool",
    "where u from": "where do you live", "wya": "where do you live", "idk tbh": "i don't know", "idek": "i don't know", "ion know": "i don't know",
    "im so done": "im so stressed", "im done fr": "im so stressed",
    "whats poppin": "how are you", "whats crackin": "how are you", "whats poppin bro": "how are you", "ihy": "i hate you", "mb": "my bad",
    "sry": "sorry", "soz": "sorry", "we good": "im good", "love this": "you are cool", "lets play smth": "lets play a game", "lets play sum": "lets play a game",
    "why u so dumb": "you are so dumb", "why you so dumb": "you are so dumb",
    # Iraqi and Arabic words, written in English letters or in Arabic
    "marhaba": "hey", "marhabaa": "hey", "hala": "hey", "hala wallah": "hey", "ahlan": "hey", "ahlan wa sahlan": "hey", "ya eidith": "hey", "ya habibi": "hey", "habibi": "hey",
    "مرحبا": "hey", "هلا": "hey", "shlonak": "how are you", "shlonich": "how are you", "shlonk": "how are you", "shlonek": "how are you", "shlon": "how are you",
    "shlonkum": "how are you", "kaifak": "how are you", "kifak": "how are you", "kif halak": "how are you", "shaku maku": "how are you", "shako mako": "how are you", "shaku": "how are you",
    "شلونك": "how are you", "شكو ماكو": "how are you", "كيف حالك": "how are you", "shukran": "thanks", "shukran habibi": "thanks", "shukran jazeelan": "thanks", "mashkoor": "thanks", "mashkora": "thanks",
    "tislam": "thanks", "tislamin": "thanks", "yislamo": "thanks", "شكرا": "thanks", "ma3a salama": "bye", "maa salama": "bye", "ma salama": "bye", "ma3 salama": "bye", "maasalama": "bye",
    "fi aman allah": "bye", "fi amanillah": "bye", "allah wiyak": "bye", "allah wiyach": "bye", "yalla bye": "bye", "مع السلامة": "bye",
    "zain": "im good", "zen": "im good", "zein": "im good", "zain alhamdulillah": "im good", "alhamdulillah": "im good", "tamam": "im good", "الحمد لله": "im good", "la": "no", "laa": "no", "لا": "no",
    "bey": "bye", "bai": "bye", "byee": "bye", "bye bye": "bye",
}
CAN_BE_NAME = {"zain", "zein", "hala", "salam", "ahlan"}          # also real names: "Zain" at hello is a person
SLANG_YES = {"ee", "aywa", "naam", "ey", "اي", "نعم", "aight bet", "ok bet", "okay bet", "yw", "np", "bet", "yessir", "yuh", "aight", "ight", "oki", "okie", "yeah", "say less", "word", "yep yep", "fasho", "fs", "for sure", "ofc", "bet bet"}
SLANG_LINES = {
    "slang_agree": {"fr fr", "frfr", "no cap", "deadass", "ong", "on god", "facts", "fax", "real", "so real", "too real", "lowkey", "highkey", "period",
                    "ur right", "you right", "u right", "fr", "periodt", "big mood", "mood", "true", "tru", "thats facts", "thats real", "straight up", "fr tho"},
    "slang_doubt": {"cap", "thats cap", "stop the cap", "big cap", "capping", "ur capping", "you capping"},
    "slang_shock": {"sheesh", "dayum", "no way", "nah fr", "bro what", "omg", "omfg", "yooo", "yoo", "bro"},
    "slang_oof": {"yikes", "oof", "ouch", "thats tuff", "tuff", "thats rough", "rip", "f", "thats sad", "sadge"},
    "slang_bruh": {"bruh", "smh", "bruh moment", "bro really", "really bro", "come on bro"},
    "slang_win": {"w", "thats a w", "massive w", "huge w", "big w", "dub", "thats a dub"},
    "slang_loss": {"l", "thats an l", "massive l", "huge l", "big l", "take the l"},
    "slang_love": {"ur goated", "goated", "ur the goat", "the goat", "goat", "u slay", "slay", "ur based", "based", "ur fire", "fire", "ur a legend",
                   "legend", "ur valid", "valid", "w robot", "u ate", "ate"},
    "slang_mid": {"ur mid", "mid", "kinda mid", "ur so mid", "ur washed", "washed", "l robot"},
    "slang_sus": {"sus", "ur sus", "kinda sus", "thats sus", "lowkey sus", "so sus"},
    "slang_roast": {"ratio", "skill issue", "touch grass", "go touch grass", "cope", "seethe", "womp womp"},
    "slang_chill": {"vibing", "im vibing", "just vibing", "just chillin", "chillin", "im chillin", "chilling", "just chilling", "im straight", "nm", "nun",
                    "nun much", "nm u", "not much", "nothing rn", "nothin rn", "nun rn", "nothin", "just vibin", "vibin"},
    "slang_idc": {"idc", "ion care", "idgaf", "i dont care", "dont care", "whatever", "whatevs"},
    "slang_really": {"for real?", "u sure", "you sure", "r u sure", "fr?", "srsly", "u serious", "you serious", "deadass?", "for real", "foreal", "no cap?", "on god?", "really"},
    "slang_hm": {"hm", "hmm", "hmmm"},
    "salam_back": {"salam", "salaam", "salam alaikum", "salam alaykum", "assalamu alaikum", "asalamu alaikum", "as salamu alaikum", "assalam alaikum", "al salam alaikum", "السلام عليكم", "سلام"},
    "slang_khalas": {"khalas", "khalaas", "خلاص"},
    "slang_yalla": {"yalla", "yallah", "يلا"},
    "slang_tips": {"any tips", "got any tips", "any advice", "got any advice", "tips", "gimme tips", "give me tips"},
    "slang_tea": {"whats the tea", "spill the tea", "spill", "any tea", "got any tea"},
    "slang_here": {"u there", "you there", "yo u there", "yo you there", "u alive", "you alive", "hello?", "hello??", "are u there", "anyone there"},
    "slang_friend": {"miss u", "i miss u", "bestie", "u my homie", "ur my homie", "homie", "my homie", "my guy", "gang"},
    "slang_wrong": {"stop lying", "ur lying", "you lying", "u lying", "thats a lie", "liar"},
    "slang_mad": {"u mad", "you mad", "u mad bro", "why u mad", "why you mad", "u angry"},
    "slang_rizz": {"i got rizz", "do u have rizz", "do you have rizz", "u got rizz", "you got rizz", "rizz", "whats ur rizz", "got rizz"},
    "slang_hang": {"wanna hang out", "wanna hang", "lets hang out", "wanna chill", "lets chill"},
}
SLANG_COOKED = re.compile(r"\b(?:im|i'm|i am|we'?re|we|got me|so)\s+(?:so |lowkey |fully |absolutely )?cooked\b|\bcooked (?:me|us)\b", re.IGNORECASE)
SLANG_THING = re.compile(r"^\W*(?:my |the |this |that |these |those )?([a-z' ]{2,24}?)\s+(?:is|was|are|were|be|so)\s+(?:so |lowkey |kinda |straight |pure )?"
                         r"(ass|mid|trash|garbage|fire|goated)\W*$", re.IGNORECASE)
SLANG_FEEL = re.compile(r"^\W*(?:im|i'm|i am)\s+(?:kinda |kind of |so |lowkey |really |pretty |a bit )?(sad|down|depressed|upset|stressed|anxious|lonely)\W*$|"
                        r"\bgot me (?:so |lowkey |really )?(?:stressed|sad|down|anxious|tired)\b", re.IGNORECASE)
SLANG_SLEEP = re.compile(r"^\W*(?:i'?m|im|i am)?\s*(?:finna|boutta|bouta|about to|bout to|gonna|going to|imma)\s+(?:go\s+)?(?:sleep|to bed|bed|crash|knock out)\W*$", re.IGNORECASE)
SLANG_EAT = re.compile(r"\b(?:finna|boutta|bouta|about to|bout to|gonna|going to|imma)\s+(?:go\s+)?(?:eat|grab food|get food|grab some food|get some food)\b", re.IGNORECASE)
SLANG_LAUGHING = re.compile(r"^\W*(?:im|i'm)\s+(?:dead|dying|crying|weak)\s+(?:lol|lmao|haha+|lmfao)\W*$", re.IGNORECASE)
# ---------- Changing the subject without saying so ----------
GAME_STILL = re.compile(r"\b(?:hint|clue|repeat|again|what do you mean|give up|the answer|idk|i don'?t know|dunno|no idea|not sure|"
                        r"first|second|former|latter|both|neither|either|skip|pass|another)\b", re.IGNORECASE)
GAME_GUESS = re.compile(r"^\W*(?:is it|maybe|probably|i think|i guess|i'?d (?:say|pick|go)|i would|i pick|i choose|i'?ll (?:take|go|pick)|its|it'?s|a|an|the)\b",
                        re.IGNORECASE)
NEW_REQUEST = re.compile(r"^\W*(?:capital of|what|whats|what's|who|whos|who's|how|where|when|why|do you|did you|are you|can you|could you|will you|would you like|"
                         r"tell me|give me|show me|teach me|let'?s|lets)\b", re.IGNORECASE)
MY_NEWS = re.compile(r"^\W*(?:i|im|i'm|my|we|our)\b", re.IGNORECASE)
PLAIN_WORDS = {"would", "you", "rather", "or", "be", "able", "to", "have", "always", "for", "the", "of", "a", "an", "your", "rest", "life", "with", "without",
               "no", "and", "in", "on", "too", "super", "every", "month", "i", "my", "is", "it", "what", "do"}
# Several things in one message, with no numbers: "whats 2+2 and who made you"
RUN_ON_JOIN = re.compile(r"(?:\s*[,;]?\s+(?:oh and|and then|and also|and|also|then|plus|btw|by the way)\s+|\s*[,;.?!]+\s+)"
                         r"(?=(?:capital of|what|whats|what's|who|whos|who's|how|where|why|when|are you|do you|can you|"
                         r"could you|will you|tell me|give me|say)\b)", re.IGNORECASE)
RUN_ON_ASKS = re.compile(r"(?<!\bknow)(?<!\bwonder)(?<!\bsure)(?<!\bforgot)(?<!\btell)(?<!\babout)(?<!\basked)(?<!\bsee)\s+"
                         r"(?=(?:whats|what's|what is|what can|who is|how are|how old|do you|are you|can you)\b)", re.IGNORECASE)
THEN_ANOTHER = re.compile(r"^(\W*(?:tell me|give me))\s+(.+?)\s+(?:and then|then|and)\s+((?:a|an|another)\s+\w+)\W*$", re.IGNORECASE)
WHAT_CAN_YOU = re.compile(r"^\W*what (?:can|could) (?:you|u) (?:explain|teach|tell me about|help with|do)\b", re.IGNORECASE)
CAN_DO_MATH = re.compile(r"^\W*(?:can|do|could) (?:you|u) (?:do|know|solve) (?:math|maths|sums)\W*$", re.IGNORECASE)
WHY_HER_NAME = re.compile(r"\bwhy (?:are|r) (?:you|u) (?:called|named)\b|\bwhy (?:is|was) (?:your|ur) name\b|\bwho named (?:you|u)\b", re.IGNORECASE)
ASKS_MYSELF = re.compile(r"\b(?:should|do|can|would|could) i\b", re.IGNORECASE)
OFFER_TAIL = re.compile(r"\s*(?:(?:Want|Should|Another|Do you want|Wanna|How about you|How are you|Tell me about|Ask me|What's a|What's something|How was)\b[^.!?]*\?|"
                        r"(?:Tell me about your hobbies|Ask me [^.!?]*)[.!])\s*$")
SLANG_LAUGH_OR_SAD = {"dead", "crying", "im weak", "im crying", "im deceased", "deceased", "im screaming", "screaming"}
SLANG_FILLER = re.compile(r"^\W*(?:(?:(?:hey|hi|hello|ok|okay|yo) (?:eidith|edith)|eidith|edith|wallah|walla|habibi|yalla|anyway|anyways|btw|bruh|bro|yo|ayo|aye|ay|um|uh|ngl|tbh|fr|lowkey|highkey|deadass|honestly|nah fr|no cap|on god|ong|istg|imo|like|real quick|"
                          r"quick question|okay so|ok so|pls|please)\W+)+(?=\w)", re.IGNORECASE)
SLANG_ION = re.compile(r"^\W*ion\s+(know|care|want|like|think|get|wanna|even)\b", re.IGNORECASE)
SLANG_END = re.compile(r"\W+(?:habibi|wallah|please|btw|bro|bruh|fam|tho|though|fr|fr fr|ngl|tbh|no cap|rn|af|lol|lmao|ong|on god|deadass|pls|plz)(?=\W*$)", re.IGNORECASE)
HYPERBOLE_DEAD = re.compile(r"^\W*(?:im|i'm|i am) (?:dead|dying)\W*$", re.IGNORECASE)


def slang_key(text):
    """'BRUHH!!' -> 'bruh', 'sheeeesh' -> 'sheesh', "fr?" stays 'fr?'."""
    key = re.sub(r"\s+", " ", text.lower().replace("'", "")).strip(" .,!~")
    key = re.sub(r"(.)\1{2,}", r"\1\1", key)
    return key


def slang_keys(text):
    key = slang_key(text)
    shorter = re.sub(r"([a-z])\1(\??)$", r"\1\2", key)         # "bruhh" -> "bruh", but "oof" and "all" stay
    bare = re.sub(r"\s+(?:bro|bruh|fam|man|dude|gang|eidith|edith)$", "", key)  # "bet bro" -> "bet"
    return key, shorter, bare


DAY_ASK = re.compile(r"\bwhat (?:day|date) (?:is|was|will it be|will be) (tomorrow|yesterday|the day after tomorrow)\b|"
                     r"\bwhat (?:day|date) (?:is it )?in (\d{1,3}) days\b", re.IGNORECASE)
# A request ("tell me a joke", "can you sing"): in a sad moment it still gets done, not sympathy
REQUEST_START = re.compile(r"^\W*(?:ok(?:ay)?\s+|please\s+|pls\s+)?(?:tell me|can you|could you|will you|show me|give me|let'?s|"
                           r"play|sing|teach me|quiz me|explain|help me|what is|what'?s|whats|who is|how do)\b", re.IGNORECASE)

# ---------- Staying on a subject from her encyclopedia (brain.py: _about_subject) ----------
# "where?" right after "when was she born?" = "where was she born?"
BARE_WH = re.compile(r"^\W*(?:and |ok |okay |so )?(when|where|how|who)\W*$", re.IGNORECASE)
HE_OR_SHE = re.compile(r"\b(?:(he|him|his)|(she|her|hers))\b", re.IGNORECASE)
THINK_OF = re.compile(r"\bwhat do (?:you|u) think (?:about|of) (?:he|him|she|her)\W*$", re.IGNORECASE)
AGE_DIED = re.compile(r"^\W*(?:and |so |ok |okay )?how old was (.{2,40}?) when (?:he|she|they) (?:died|passed away)\W*$", re.IGNORECASE)
# "which one is bigger?", "what's bigger, the sun or the moon?"
COMPARE = re.compile(r"^\W*(?:(?:and|so|ok|okay|then)\W+)*(?:which|what|who)(?:'?s| is)?(?: one| of them| planet)?(?:'?s| is)? "
                     r"(bigger|larger|smaller|taller|older|heavier|faster|hotter|colder)\b\W*(.*?)\W*$", re.IGNORECASE)
COMPARE_ASKS = {"bigger": "big", "larger": "big", "smaller": "big", "taller": "tall", "older": "old",
                "heavier": "heavy", "faster": "fast", "hotter": "hot", "colder": "cold"}
# "did she have kids" is the next question, never the answer she asked to be taught
ASKS_NOT_TEACHES = re.compile(r"^\W*(?:and |so |but )?(?:did|does|do|is|are|was|were|has|have|had|can|could|will|would|should) "
                              r"(?:he|she|it|they|we|there)\b", re.IGNORECASE)
# Questions about her own encyclopedia
BOOK_SIZE = re.compile(r"\bhow (?:big|large|long) is (?:your|ur) (?:encyclopedia|wikipedia|knowledge)\b|"
                       r"\bhow many (?:wikipedia |encyclopedia )?articles (?:do (?:you|u) (?:have|know)|are (?:there )?in your)\b", re.IGNORECASE)
BOOK_DATE = re.compile(r"\b(?:your|ur) (?:information|info|facts?|knowledge|encyclopedia|wikipedia) (?:up to date|updated|recent|new|old)\b|"
                       r"\bhow (?:old|new|recent) (?:is|are) (?:your|ur) (?:information|info|facts?|knowledge|encyclopedia|wikipedia)\b", re.IGNORECASE)
BOOK_SOURCE = re.compile(r"\bwhere (?:do|did) (?:you|u) (?:get|find) (?:your|ur|all (?:your|this|the)) (?:information|info|facts?|knowledge)\b", re.IGNORECASE)
BOOK_GAPS = re.compile(r"^\W*(?:so |and |ok )?what (?:don'?t|do not|dont) (?:you|u) know\W*$", re.IGNORECASE)
CAN_BE_WRONG = re.compile(r"^\W*(?:so |and |but )?(?:can|could) (?:you|u) (?:ever )?(?:be wrong|make mistakes|get things wrong)\W*$", re.IGNORECASE)

# ---------- Someone is hurting them ("my dad hits me") ----------
# She answered "Aww, family. Annoying sometimes". Checked before everything except CRISIS.
# Only PEOPLE ("the idea hit me" is fine), and not games ("my dad beats me at chess").
# "My friend hurt me" is usually about feelings, so "hurt" needs "physically".
_PERSON = (r"(?:he|she|they|someone|somebody|(?:my|the|our|his|her) (?:\w+ )?(?:dad|father|mom|mum|mother|parents?|step ?dad|step ?mom|"
           r"step ?father|step ?mother|brothers?|sisters?|uncles?|aunts?|cousins?|grandpa|grandma|grandfather|grandmother|"
           r"husband|wife|boyfriend|girlfriend|bf|gf|partner|ex|teachers?|coach|boss|roommates?|neighbou?rs?|bull(?:y|ies)|"
           r"classmates?|friends?|family|babysitter))")
_OFTEN = r"(?: (?:always|often|sometimes|still|really|just|keeps?|kept|is|are|was|were|has|have|been|used to|would|will|did|also|even|never stops?))*"
_HIT = (r"(?:hits?|hitting|beats?|beating|beaten|punch(?:es|ed|ing)?|kick(?:s|ed|ing)?|slap(?:s|ped|ping)?|"
        r"chok(?:es?|ed|ing)|abus(?:es?|ed|ing)|physically (?:hurts?|hurting)|molest(?:s|ed|ing)?|rap(?:es?|ed|ing))")
BEING_HURT = re.compile(
    rf"\b{_PERSON}{_OFTEN} {_HIT} me\b(?! up\b| (?:at|in|on) (?!home\b|the (?:face|head|arm|leg|back|stomach|street)\b|my\b|school\b|front\b|purpose\b)"
    rf"| by \d| with (?:a|an|the|his|her|their) (?:\w+ )?(?:ideas?|jokes?|questions?|news|facts?|advice)\b| to (?:it|the)\b)"
    rf"|\b{_PERSON}{_OFTEN} touch(?:es|ed|ing)? me (?:inappropriately|sexually|there|down there|in (?:a |an )?(?:bad|weird|wrong|inappropriate))"
    r"|\bi(?:'?m| am| was|'?ve been| have been| keep| get)(?: \w+)? (?:being |getting )?(?:abused|molested|raped|beaten up)\b"
    r"|\bi(?:'?m| am) (?:being|getting) (?:hit|beaten)\b(?! (?:at|in) (?!home\b|school\b))", re.IGNORECASE)

# --newgpt: the whole-chat GPT learned from chats between PEOPLE, so it makes up a human life without
# saying "I" ("Eating out and partying all day", "Hunting and working", "I like the broncos")
MADE_UP_LIFE = re.compile(
    r"^\W*(?:(?:just|mostly|been|currently|still|only|nothing much,?|not much,?)\s+)?\w+ing\b(?! (?:you|it|that|this)\b)|"
    r"\bi\s*(?:'?m|am)\s+(?:just\s+)?\w+ing\b|\bi\s+(?:love|like|enjoy|play|watch|work|live|have|had|went|go|eat|ate|drink|"
    r"study|studied|cook|travel|own|got|was|used to)\b(?!\s+(?:that|it|this|your|you|hearing|talking)\b)|"
    r"\b(?:my|our)\b|\b(?:party|partying|drinking|hunting|smoking|dating|married|wife|husband|kids|job|boss|"
    r"college|school|office|apartment|house|car)\b", re.IGNORECASE)
