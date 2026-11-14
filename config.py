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
MODEL_FILE = MODELS_DIR / "intent_model.joblib"   # created by train.py

# ---------- Personality ----------
ROBOT_NAME = "Eidith"
LANGUAGE = "en"   # only English for now; Arabic would need its own intents file

# ---------- Brain ----------
# If the classifier's best guess is less sure than this (0.0 to 1.0),
# Eidith says a fallback line instead of guessing.
# Tested: real sentences score ~0.8-0.99, off-topic ones ~0.15-0.45.
CONFIDENCE_THRESHOLD = 0.50

# Training settings (used by train.py)
CV_FOLDS = 5          # cross-validation folds for the accuracy report
RANDOM_SEED = 42      # makes results repeatable

# ---------- Chat ----------
DEBUG = True                        # show [intent, confidence] after each reply
QUIT_WORDS = ["quit", "exit"]       # typing one of these closes the program
