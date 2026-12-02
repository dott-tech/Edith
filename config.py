"""
config.py - every setting and file path for Edith, in one place.

To move the robot to a Raspberry Pi, you should only ever need to change
values in this file. All paths are built relative to this file's folder,
so the project works no matter where you copy it.
"""
import os
from pathlib import Path

# ---------- Folders and files ----------
BASE_DIR = Path(__file__).resolve().parent   # the folder this file is in
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

INTENTS_FILE = DATA_DIR / "intents.json"          # training data (you edit this)
MEMORY_FILE = DATA_DIR / "memory.json"            # what Edith remembers about people
ERRORS_FILE = DATA_DIR / "errors.txt"             # bugs she survived (safe_respond in main.py)
UNKNOWN_LOG = DATA_DIR / "unknown.txt"            # sentences Edith didn't understand
# Every conversation, one text file per person, so real chats can become tests (private:
# never committed, "forget me" deletes it). False = no chat log at all.
CHAT_LOG_DIR = DATA_DIR / "chat_logs"
SAVE_CHAT_LOG = True
KNOWLEDGE_FILE = DATA_DIR / "knowledge.json"      # trivia questions and answers
WORD_MEANINGS_FILE = DATA_DIR / "word_meanings.json"   # synonyms + positive/negative words
CLINC_FILE = DATA_DIR / "clinc_examples.json"     # made by tools/import_clinc.py
EXTERNAL_DIR = DATA_DIR / "external"              # downloaded datasets (tools/download_datasets.py)
WORD_VECTORS_DIR = MODELS_DIR / "word_vectors"    # made by tools/train_word_vectors.py
# made by tools/build_replies.py: v2 = 587,675 replies from 7 datasets (2026-11-17) if it's there,
# else the first version (93,571 replies from 3 datasets)
LEARNED_REPLIES_FILE = next((f for f in (MODELS_DIR / "learned_replies_v2.joblib", MODELS_DIR / "learned_replies.joblib")
                             if f.exists()), MODELS_DIR / "learned_replies.joblib")
EMOTION_MODEL_FILE = MODELS_DIR / "emotion_model.joblib"       # made by tools/train_emotions.py
# made by tools/train_gpt.py: the large GPT (20.4M parameters, trained on the GPU, reads
# context) if it's there, else the medium one (6.3M), else the small one (1.6M)
GPT_FILE = next((f for f in (MODELS_DIR / "tiny_gpt_large.pt", MODELS_DIR / "tiny_gpt_medium.pt",
                             MODELS_DIR / "tiny_gpt.pt") if f.exists()),
                MODELS_DIR / "tiny_gpt.pt")
ENCYCLOPEDIA_FILE = MODELS_DIR / "encyclopedia.db"               # made by tools/build_encyclopedia.py
# Big files that shouldn't sync to OneDrive live outside the project folder.
# On the Raspberry Pi, set the EIDITH_DATA environment variable or change this line.
BIG_DATA_DIR = Path(os.environ.get("EIDITH_DATA", Path.home() / "eidith_data"))
FULL_WIKIPEDIA_FILE = BIG_DATA_DIR / "wikipedia_en.db"       # made by tools/build_full_wikipedia.py (2.9 GB)
LEARNED_FILE = DATA_DIR / "learned.json"          # sentences learned while talking
TAUGHT_KNOWLEDGE_FILE = DATA_DIR / "taught_knowledge.json"   # trivia people taught her
MODEL_FILE = MODELS_DIR / "intent_model.joblib"   # created by train.py
BEST_SETTINGS_FILE = MODELS_DIR / "best_settings.json"       # found by train.py's grid search
REPORTS_DIR = BASE_DIR / "reports"                # train.py saves its report + chart here

# ---------- Personality ----------
ROBOT_NAME = "Edith"
LANGUAGE = "en"   # only English for now; Arabic would need its own intents file

# ---------- Brain ----------
# If the classifier's best guess is less sure than this (0.0 to 1.0),
# Edith says a fallback line instead of guessing.
# Tested with 40 intents: real sentences mostly score 0.7-0.99,
# off-topic ones up to ~0.6. A polite "I didn't get that" beats a wrong answer.
CONFIDENCE_THRESHOLD = 0.60
# Second opinion: is the message similar to anything she was trained on?
# - classifier at least TRUST_CONFIDENCE sure: trust it
# - between CONFIDENCE_THRESHOLD and that: the message must ALSO be at least
#   MIN_CLOSENESS similar (0..1) to some training example
# Measured with the 3x data (train.py report): 0.45 catches as many off-topic
# messages as 0.55 (only 8% slip through) but answers 7% more real ones.
TRUST_CONFIDENCE = 0.90
MIN_CLOSENESS = 0.45
# Context: after Edith asks "How about you?", mood answers are more likely.
# The intents listed in "expect_next" get their probability multiplied by this.
CONTEXT_BOOST = 1.5
# Messages with two parts ("im good, what should we talk about") get two
# answers only if EACH part is understood at least this well
TWO_PART_THRESHOLD = 0.70

# Knowledge base (trivia). Scores are similarity from 0.0 to 1.0.
# Tested: real matches score 0.77-1.0; questions it doesn't know
# (e.g. "capital of Spain") still score ~0.6-0.66 against the closest one.
KNOWLEDGE_STRONG_MATCH = 0.85   # this close to a stored question: answer it right away
KNOWLEDGE_MATCH = 0.72          # classifier unsure + this close: answer it
TRIVIA_INTENT_MATCH = 0.60      # classifier says "trivia question": a looser match is fine

# ---------- Sentence building (composer.py) ----------
OPENER_CHANCE = 0.35        # how often a mood-matching opener is added ("Aw.", "Ooh!")
QUESTION_CHANCE = 0.5       # how often a follow-up question keeps the topic going
CALLBACK_CHANCE = 0.3       # how often she brings back something she remembers about you
ECHO_CHANCE = 0.85          # how often an unsure reaction says your words back ("Your exam didn't go well? Oh no.")
# Mood: mood words decide first (data/word_meanings.json). Without mood words, the
# mood classifier must be this sure, otherwise she reacts neutrally. It learned
# from long stories and was often confidently wrong on short sentences
# ("i think i have the flu" = 91% positive): 0.95 gave the fewest opposite moods.
MOOD_MODEL_SURE = 0.95

# ---------- Learned replies (replies.py) ----------
USE_LEARNED_REPLIES = True
LEARNED_REPLY_MIN = 0.75    # how similar a stored message must be to use its human reply
                            # (measured: ~82% of replies were good at 0.65; stricter is safer.
                            # Below this she builds her own reaction instead: composer.py)
LEARNED_REPLY_STRONG = 0.85 # for life-topic statements, a human reply this close beats the general topic reply
# "bye" / "someone else wants to talk" end the conversation: only with this much confidence
ENDING_CONFIDENCE = 0.85
# A statement about your life ("i'm going to the gym") gets a topic reply only if the
# classifier is at least this sure; otherwise a mood-matching reaction (measured:
# wrong topic replies were 0.61-0.85 sure, right ones mostly 0.93+)
PERSONAL_TOPIC_CONFIDENCE = 0.90

# ---------- Edith's tiny GPT (gpt.py) ----------
USE_GPT = True              # needs PyTorch + tools/train_gpt.py; Edith works without it
# Where her GPT and reader run: "auto" = the graphics card if PyTorch can use one
# (the eidith-gpu venv), otherwise the CPU. "cpu" or "cuda" to force one.
# On the GPU the CPU stays free for her voice and face, so they don't stutter.
DEVICE = "auto"
# The reader (reader.py): the GPT fine-tuned to read intents, made by tools/train_reader.py --all.
# Its probabilities are averaged with the classifier's: READER_WEIGHT = the reader's share.
USE_READER = True
READER_FILE = MODELS_DIR / "reader.pt"
READER_WEIGHT = 0.5
# How well a reply must fit the message to pass the GPT judge. Measured on 12 good
# and 10 bad replies: 0.3 rescues 5/12 good replies the strict rule rejected and
# lets through none of the topic jumps (only 1 made-up claim, not a topic jump)
GPT_FIT_MIN = 0.3
GPT_CREATIVE_TRIES = 8      # creative mode: sentences written, the best one that passes the filter is said

# ---------- Encyclopedia (encyclopedia.py: Simple English Wikipedia + WordNet) ----------
USE_ENCYCLOPEDIA = True     # needs tools/build_encyclopedia.py; Edith works without it
ENCYCLOPEDIA_SENTENCES = 2  # sentences she says at a time ("tell me more" gives the next ones)
ENCYCLOPEDIA_ANSWER_MIN = 1.0   # how well a sentence must match a question to be the answer
SUBJECT_TURNS = 5           # "how big is it?" means the last subject for this many messages

# ---------- Learning from conversations ----------
LEARNING_ENABLED = True
# A sentence someone taught her counts this many times in training (one lesson among
# 8,000 examples would barely change anything). An exact repeat of a lesson is used directly.
LESSON_WEIGHT = 3
# Who may teach Edith. Empty list = anyone she talks to.
# Example: TEACHERS = ["ali"]  -> only Ali's lessons are saved.
TEACHERS = []
# If the classifier's confidence is between ASK_THRESHOLD and
# CONFIDENCE_THRESHOLD, Edith asks "did you mean...?" instead of giving up.
ASK_THRESHOLD = 0.30
# After asking "did you mean...?", wait at least this many messages before asking again
ASK_COOLDOWN = 3
# "no, I mean ..." corrections: the original sentence is learned only if the
# correction is a rewording of it (at least this similar, 0..1).
# Measured with word vectors on: rewordings score 0.48-0.78, new requests 0.28-0.35.
# (Very different wordings, like "whats ur age" vs "how old are you", score ~0.25
# and aren't learned: she just answers them.)
CORRECTION_SIMILARITY = 0.45

# Training settings (used by train.py)
TEST_SIZE = 0.2       # 20% of examples are hidden from training and used as a final test
CV_FOLDS = 5          # cross-validation folds used by the grid search
AUGMENT = True        # also train on typo variants ("i'm" -> "im", "you" -> "u")
USE_WORD_VECTORS = True   # add learned word meanings (needs tools/train_word_vectors.py first)
RANDOM_SEED = 42      # makes results repeatable

# ---------- Voice (phase 2) ----------
VOICE_ENABLED = True
VOICE_ENGINE = "kokoro"      # "kokoro" (natural) or "piper" (fast, good for the Pi).
                             # If the chosen one fails, the other is used automatically.
SPEAKER_NAME = None          # part of the speaker's name, e.g. "USB"; None = default speaker
VOICES_DIR = MODELS_DIR / "voices"

# Tuned with tools/voice_tuner.py
VOICE_SPEED = 1.1            # higher = faster
VOICE_PITCH = 1.05           # 1.0 = natural; higher = younger/brighter
VOICE_PAUSE = 0.30           # seconds of pause between sentences
# Replies are cut into chunks of whole sentences so she starts talking sooner (voice.py):
VOICE_FIRST_CHUNK_CHARS = 60 # the first chunk: about 1.5 s of work before she starts talking
VOICE_CHUNK_GROWTH = 1.4     # each next chunk can be this much longer (made while the last one plays)
VOICE_CHUNK_CHARS = 200      # the longest chunk
VOICE_THREADS = 6            # CPU threads for Kokoro (None = half the cores); the rest stay free for the face

KOKORO_MODEL = VOICES_DIR / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES = VOICES_DIR / "voices-v1.0.bin"
KOKORO_BLEND = ("af_heart", "af_bella")   # Edith's voice is a mix of these two
KOKORO_MIX = 0.5                          # share of the first voice

PIPER_MODEL = VOICES_DIR / "en_US-hfc_female-medium.onnx"
PIPER_SPEED = 1.05
PIPER_NOISE = 0.6            # expressiveness: higher = livelier, lower = smoother

# Words the voice says wrong: write how they should sound
PRONUNCIATIONS = {"Edith": "Ee-dith", "Eidith": "Ee-dith"}   # (the second one is her old spelling)

# ---------- Listening (phase 3: ears.py) ----------
LISTENING_ENABLED = True     # False = typing only
WHISPER_MODEL = "small.en"   # tiny.en / base.en / small.en (tools/download_whisper.py)
                             # small.en hears better (fewer wrong words); until it's downloaded, base.en is used
# Measured with her own voice saying 12 sentences: base.en 4.9% wrong words, small.en 2.5%;
# small.en takes 0.73 s a sentence on the graphics card, 2.75 s on the CPU
WHISPER_DEVICE = "auto"      # "auto" = the graphics card if it works, else the CPU; or "cpu" / "cuda"
WHISPER_DIR = MODELS_DIR / "whisper"
MIC_NAME = None              # part of the microphone's name, e.g. "USB"; None = system default
LISTEN_MODE = "push"         # "push": press Enter to talk / "auto": she listens all the time
SILENCE_SECONDS = 2.0        # this much quiet after you speak = you're done (1.0 cut people off between
                             # sentences; press Enter to finish sooner)
MAX_LISTEN_SECONDS = 15      # longest she records at once
NO_SPEECH_SECONDS = 6        # push mode: if you say nothing for this long, she stops listening
# Words Whisper might hear instead of her name
HEARD_AS_NAME = ["edith", "eidith", "idith", "eadith", "e dith", "ee dith", "edith's"]   # not "edit": that's a real word

# ---------- Chat ----------
DEBUG = True                        # show [intent, confidence] after each reply
# If the person says nothing for this long, Edith assumes they left,
# says bye and falls asleep until someone wakes her (phase 5).
IDLE_TIMEOUT_SECONDS = 120

# ---------- Sleep mode + sound effects (phase 5) ----------
SLEEP_MODE = True        # after goodbye / silence / "go to sleep": eyes close, z z z, until woken
# While asleep: any typed line, Enter or the space bar wakes her. With LISTEN_MODE = "auto",
# speech wakes her only if it has one of these (so background noise doesn't)
WAKE_WORDS = ["wake up", "hey", "hi", "hello", "eidith", "edith", "good morning", "are you there", "yo"]
SOUNDS = True            # little chimes (sounds.py): listening, learned something, falling asleep, waking up
SOUND_VOLUME = 0.25      # 0..1, compared to her voice

# ---------- Camera (phase 6: camera.py) ----------
CAMERA_ENABLED = True    # needs opencv-contrib-python and a camera; Edith works without it
CAMERA_INDEX = 0         # which camera (this laptop: 0 = the integrated webcam; 1 and 2 are dark)
CAMERA_DSHOW = True      # Windows: open it with DirectShow (opens fast); ignored elsewhere
CAMERA_MIRROR = False    # True if her eyes look AWAY from you instead of at you
CAMERA_FPS = 10          # pictures checked per second (faces don't move that fast)
CAMERA_WAKE_SECONDS = 1.0   # asleep: a face this long in front of her wakes her up
# The face FINDER: YuNet (tools/download_face_model.py, 230 KB); without it, the Haar cascade
FACE_DETECTOR_FILE = MODELS_DIR / "faces_model" / "face_detection_yunet_2023mar.onnx"
FACE_DETECT_SCORE = 0.8  # how sure YuNet must be that it's a face (measured on you: 0.89-0.92)
FACES_DIR = BASE_DIR / "faces"   # face photos + the trained recognizer (personal data, never in git)
FACE_PHOTOS = 20         # photos taken when someone says she can remember their face
# LBPH distance (small = same person), the MEDIAN over 1.5 s. Measured on this laptop (Nov 20),
# the person she learned from 20 photos: median 65-74 a few minutes later, 82-88 fifteen minutes
# later (single frames 60-111). So: at or below FACE_SURE_DISTANCE "I know that face!", up to
# FACE_MATCH_DISTANCE "Is that you, Dott?" (a question costs nothing), above: she asks the name.
# Every confirmed visit adds photos (camera.learn_more), so the distances should drop over time.
# Tune with  python camera.py  (shows the distance live).
FACE_SURE_DISTANCE = 62
FACE_MATCH_DISTANCE = 95
FACE_MAX_PHOTOS = 60     # per person: the newest ones are kept
ASK_TO_REMEMBER_FACE = True   # ask "want me to remember your face?" (she never saves one without a yes)
QUIT_WORDS = ["quit", "exit"]       # typing one of these closes the program

# ---------- Face (phase 4: face.py) ----------
FACE_ENABLED = True                 # needs pygame-ce and a screen; Edith works without it
FACE_FULLSCREEN = True              # fill the whole screen (her window is the whole app); F11 = window
FACE_SIZE = (900, 640)              # window size (the chat panel needs room under the face)
FACE_CHAT = True                    # the window is also the chat: bubbles + a text box (no terminal needed)
FACE_CHAT_PANEL = 0.36              # how much of the window the chat panel takes (bottom part)
FACE_FPS = 30                       # frames per second (voice.level() also changes 30 times a second)
FACE_COLOR = (0, 190, 255)          # electric blue, her favorite color
FACE_SUBTITLES = True               # show what she says (and what she heard) under the face
FACE_HOLD_SECONDS = 4.0             # how long an expression stays after she finishes talking
DISCUSSION_TURNS = 3          # discussion.py: a discussion stays open this many messages after her last move
BRIDGE_EVERY = 8              # a stalled chat gets a new topic at most once per 8 messages (was 4: too naggy)
# Something from a PREVIOUS conversation ("how did your exam go?") is asked once, and only
# after this many messages (never right at hello, never about this same conversation)
FOLLOW_UP_AFTER = 4
PROFILE_CALLBACK_CHANCE = 0.5  # user_profile.py: how often a returning person is greeted with something she learned about them
SODA_EVERY = 4                # tools/build_replies.py: use every 4th SODA conversation (it has 1.2 million)
CONTEXT_REPLY_BONUS = 0.1     # replies.py: bonus for a human reply whose earlier turn looked like ours
GPT_SODA_EVERY = 16           # tools/train_gpt.py --context: use every 16th SODA conversation (fits one night of training)


# ---------- Event mode: strangers walk up and talk to her ----------
# Start her with:  python main.py --event   (or the "Edith Event" desktop icon)
# Every path below points to an empty temporary folder, so her real memory, lessons, chat
# logs and face photos are never even opened, and nothing a visitor says is kept.
import sys
import tempfile

# A class test (python main.py --classtest, the "Edith Class Test" icon) is event mode, except it
# KEEPS every chat, and the face photos of people who say yes, to fix her afterwards (class_log.py)
CLASS_TEST = "--classtest" in sys.argv or os.environ.get("EIDITH_CLASS") == "1"
CLASS_TEST_DIR = Path(os.environ.get("EIDITH_CLASS_DIR") or BIG_DATA_DIR / "class_test" / __import__("time").strftime("%Y-%m-%d_%H%M"))
# The EXPERIMENTAL whole-chat GPT (chat_gpt.py), only with "python main.py --newgpt": when her
# brain is unsure what to say to a statement, the new models write and pick the reply instead
NEW_GPT = "--newgpt" in sys.argv or os.environ.get("EIDITH_NEWGPT") == "1"
EVENT_MODE = CLASS_TEST or "--event" in sys.argv or os.environ.get("EIDITH_EVENT") == "1"
EVENT_IDLE_SECONDS = 60       # nobody talks for this long: she resets for the next person
EVENT_ERRORS_FILE = DATA_DIR / "event_errors.txt"   # crashes only: never what visitors said
EVENT_PRESENTER = "dott"      # her creator: greeted as "my creator" at the event
# Also load the faces saved before (each person said yes then), so she can say their name.
# Only the face photos are copied: never their memory or chats. False = the presenter only.
EVENT_KNOWN_FACES = True
EVENT_KNOWN_PEOPLE = []       # filled below: whose saved faces she loaded (not the presenter)
EVENT_GUEST_MINUTES = 10      # a guest's face photos are deleted after this long
EVENT_MAX_GUESTS = 5          # LBPH gets less reliable with many faces: only the newest few
EVENT_FACE_SURE = 72          # LBPH distance: at or below = "I know that face!"
EVENT_FACE_ASK = 85           # up to here = "Is that you, Sara?"; above = a stranger
EVENT_FACE_OFFER_AFTER = 2    # she offers to remember your face after this many messages
if EVENT_MODE:
    import shutil
    for old in Path(tempfile.gettempdir()).glob("eidith_event_*"):   # left by a crash or a power cut: a guest's chat
        try:                                  # (a folder still in use has its lock file open: Windows refuses
            gone = old.with_name(old.name + "_old")     # the rename, so a second copy can't wipe a running one)
            old.rename(gone)
            shutil.rmtree(gone, ignore_errors=True)
        except OSError:
            pass
    EVENT_DIR = Path(tempfile.mkdtemp(prefix="eidith_event_"))
    EVENT_LOCK = open(EVENT_DIR / ".lock", "w")
    MEMORY_FILE = EVENT_DIR / "memory.json"
    LEARNED_FILE = EVENT_DIR / "learned.json"
    TAUGHT_KNOWLEDGE_FILE = EVENT_DIR / "taught_knowledge.json"
    UNKNOWN_LOG = EVENT_DIR / "unknown.txt"
    CHAT_LOG_DIR = EVENT_DIR / "chat_logs"
    _saved_faces = FACES_DIR                       # copies only: the real faces/ folder is never changed
    FACES_DIR = EVENT_DIR / "faces"
    FACES_DIR.mkdir()
    for _person in (sorted(p for p in _saved_faces.iterdir() if p.is_dir()) if _saved_faces.is_dir() else []):
        if _person.name == EVENT_PRESENTER or EVENT_KNOWN_FACES:
            shutil.copytree(_person, FACES_DIR / _person.name)
            if _person.name != EVENT_PRESENTER:
                EVENT_KNOWN_PEOPLE.append(_person.name)
    SAVE_CHAT_LOG = False
    LEARNING_ENABLED = False      # nobody can teach her anything today
    ASK_TO_REMEMBER_FACE = False
    IDLE_TIMEOUT_SECONDS = EVENT_IDLE_SECONDS
    LISTEN_MODE = "push"          # she only listens while someone holds Space
    FACE_FULLSCREEN = True
