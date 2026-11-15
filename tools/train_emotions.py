"""
train_emotions.py - teach Eidith to feel the MOOD of what you say.

    python tools/train_emotions.py

EmpatheticDialogues (Rashkin et al., 2019, CC BY-NC 4.0) has 25,000 short
situations people wrote, each labeled with one of 32 emotions:
    "My best friend didn't text me back all week."  -> lonely
    "I finally passed my driving test!"             -> proud

We group the 32 emotions into 3 moods (positive / negative / neutral) and
train a small classifier (TF-IDF + logistic regression, like the main brain).
Sentence building (composer.py) uses it to choose "Aw." vs "Ooh!" and a
sympathetic or happy reaction. A word list can't do this well: it sees
"BEST friend" as positive and misses "didn't".

Output: models/emotion_model.joblib (+ an accuracy report on unseen situations)
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

import config

MOODS = {
    "positive": ["excited", "proud", "grateful", "impressed", "hopeful", "confident", "joyful", "content",
                 "caring", "trusting", "faithful", "prepared"],
    "negative": ["sad", "angry", "afraid", "annoyed", "lonely", "guilty", "disappointed", "devastated",
                 "embarrassed", "anxious", "terrified", "disgusted", "ashamed", "apprehensive", "furious", "jealous"],
    "neutral": ["surprised", "sentimental", "nostalgic", "anticipating"],
}
EMOTION_TO_MOOD = {emotion: mood for mood, emotions in MOODS.items() for emotion in emotions}


def load():
    texts, moods, seen = [], [], set()
    for name in ("train.csv", "valid.csv", "test.csv"):
        with open(config.EXTERNAL_DIR / "empatheticdialogues" / name, encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if len(row) < 6 or row[2] not in EMOTION_TO_MOOD:
                    continue
                # the situation (prompt) and the first thing the person said both carry the emotion
                for text, is_first in ((row[3], True), (row[5], row[1] == "1")):
                    text = text.replace("_comma_", ",").strip()
                    if is_first and text and text.lower() not in seen:
                        seen.add(text.lower())
                        texts.append(text)
                        moods.append(EMOTION_TO_MOOD[row[2]])
    return texts, moods


def main():
    texts, moods = load()
    print(f"Loaded {len(texts):,} labeled sentences")
    model = Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=3)),
        ])),
        ("classifier", LogisticRegression(C=3, max_iter=2000)),
    ])
    train_x, test_x, train_y, test_y = train_test_split(texts, moods, test_size=0.2, stratify=moods,
                                                        random_state=config.RANDOM_SEED)
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    print(f"Accuracy on unseen sentences: {accuracy_score(test_y, predictions):.1%}")
    print(classification_report(test_y, predictions, zero_division=0))
    model.fit(texts, moods)                  # final model: all the data
    joblib.dump(model, config.EMOTION_MODEL_FILE)
    print(f"Saved to {config.EMOTION_MODEL_FILE}")
    for t in ["my best friend didn't text me back", "i forgot my homework at home", "i won a free ticket",
              "my sister is getting married", "my phone fell in water", "i went to the market today"]:
        print(f"  {model.predict([t])[0]:9s} {t}")


if __name__ == "__main__":
    main()
