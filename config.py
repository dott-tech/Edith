"""
config.py - every setting and file path for Eidith, in one place.

To move the robot to a Raspberry Pi, you should only ever need to change
values in this file. All paths are built relative to this file's folder,
so the project works no matter where you copy it.
"""
from pathlib import Path

# ---------- Folders and files ----------
BASE_DIR = Path(__file__).resolve().parent   # the folder this file is in
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

INTENTS_FILE = DATA_DIR / "intents.json"          # training data (you edit this)
MEMORY_FILE = DATA_DIR / "memory.json"            # what Eidith remembers about people
UNKNOWN_LOG = DATA_DIR / "unknown.txt"            # sentences Eidith didn't understand
KNOWLEDGE_FILE = DATA_DIR / "knowledge.json"      # trivia questions and answers
LEARNED_FILE = DATA_DIR / "learned.json"          # sentences learned while talking
TAUGHT_KNOWLEDGE_FILE = DATA_DIR / "taught_knowledge.json"   # trivia people taught her
MODEL_FILE = MODELS_DIR / "intent_model.joblib"   # created by train.py
BEST_SETTINGS_FILE = MODELS_DIR / "best_settings.json"       # found by train.py's grid search
REPORTS_DIR = BASE_DIR / "reports"                # train.py saves its report + chart here

# ---------- Personality ----------
ROBOT_NAME = "Eidith"
LANGUAGE = "en"   # only English for now; Arabic would need its own intents file

# ---------- Brain ----------
# If the classifier's best guess is less sure than this (0.0 to 1.0),
# Eidith says a fallback line instead of guessing.
# Tested with 40 intents: real sentences mostly score 0.7-0.99,
# off-topic ones up to ~0.6. A polite "I didn't get that" beats a wrong answer.
CONFIDENCE_THRESHOLD = 0.60

# Knowledge base (trivia). Scores are similarity from 0.0 to 1.0.
# Tested: real matches score 0.77-1.0; questions it doesn't know
# (e.g. "capital of Spain") still score ~0.6-0.66 against the closest one.
KNOWLEDGE_STRONG_MATCH = 0.85   # this close to a stored question: answer it right away
KNOWLEDGE_MATCH = 0.72          # classifier unsure + this close: answer it

# ---------- Learning from conversations ----------
LEARNING_ENABLED = True
# Who may teach Eidith. Empty list = anyone she talks to.
# Example: TEACHERS = ["ali"]  -> only Ali's lessons are saved.
TEACHERS = []
# If the classifier's confidence is between ASK_THRESHOLD and
# CONFIDENCE_THRESHOLD, Eidith asks "did you mean...?" instead of giving up.
ASK_THRESHOLD = 0.30

# Training settings (used by train.py)
TEST_SIZE = 0.2       # 20% of examples are hidden from training and used as a final test
CV_FOLDS = 5          # cross-validation folds used by the grid search
AUGMENT = True        # also train on typo variants ("i'm" -> "im", "you" -> "u")
RANDOM_SEED = 42      # makes results repeatable

# ---------- Chat ----------
DEBUG = True                        # show [intent, confidence] after each reply
# If the person says nothing for this long, Eidith assumes they left
# and waits for the next person. (Phase 5's sleep mode builds on this.)
IDLE_TIMEOUT_SECONDS = 120
QUIT_WORDS = ["quit", "exit"]       # typing one of these closes the program
