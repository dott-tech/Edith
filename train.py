"""
train.py - teaches Eidith's brain using data/intents.json.

Run it again every time you edit intents.json:
    python train.py

What it does:
1. Loads every example sentence ("pattern") and its intent ("tag").
2. Tests the model with cross-validation and prints an accuracy report,
   so you can see how well it understands sentences it has NOT seen.
3. Trains the final model on ALL the data and saves it to models/.
"""
import json
from collections import Counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

import config


def load_training_data():
    """Return two lists: sentences (X) and their intent tags (y)."""
    with open(config.INTENTS_FILE, encoding="utf-8") as f:
        data = json.load(f)

    sentences, tags = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(pattern)
            tags.append(intent["tag"])
    return sentences, tags


def build_model():
    """
    The model is a pipeline of two steps:
    1. TF-IDF turns a sentence into numbers. It looks at the text two ways:
       - words and word pairs ("how are", "are you") capture meaning
       - character chunks ("hel", "ell", "llo") so small typos and
         speech-to-text mistakes still match
    2. Logistic regression learns which numbers go with which intent,
       and gives a probability for each intent.
    """
    words = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                            token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    return Pipeline([
        ("tfidf", FeatureUnion([("words", words), ("chars", chars)])),
        ("classifier", LogisticRegression(C=10, max_iter=3000)),
    ])


def evaluate(sentences, tags):
    """Cross-validation: train on part of the data, test on the rest, repeat."""
    smallest = min(Counter(tags).values())
    folds = min(config.CV_FOLDS, smallest)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_SEED)

    predictions = cross_val_predict(build_model(), sentences, tags, cv=splitter)
    accuracy = accuracy_score(tags, predictions)

    print(f"\n=== Accuracy report ({folds}-fold cross-validation) ===")
    print(f"Overall accuracy on unseen sentences: {accuracy:.1%}\n")
    print(classification_report(tags, predictions, zero_division=0))

    mistakes = [(s, t, p) for s, t, p in zip(sentences, tags, predictions) if t != p]
    if mistakes:
        print(f"Sentences it got wrong ({len(mistakes)}):")
        for sentence, true_tag, guess in mistakes[:20]:
            print(f"  '{sentence}'  ->  guessed {guess}, should be {true_tag}")
        print("Tip: add more varied examples to the intents that get confused.\n")


def main():
    sentences, tags = load_training_data()
    counts = Counter(tags)
    print(f"Loaded {len(sentences)} example sentences across {len(counts)} intents.")

    too_small = [tag for tag, n in counts.items() if n < 5]
    if too_small:
        raise SystemExit(f"These intents need at least 5 examples: {too_small}")

    evaluate(sentences, tags)

    model = build_model()
    model.fit(sentences, tags)   # final model learns from ALL sentences
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, config.MODEL_FILE)
    print(f"Saved trained model to {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
