"""
train.py - teaches Eidith's brain using data/intents.json.

Run it again every time you edit intents.json:
    python train.py

Steps:
1. Check intents.json for mistakes (missing replies, bad follow-ups...).
2. Split the examples: 80% for training, 20% hidden away as a final test.
3. Augmentation: add typo versions of the training sentences
   ("i'm tired" -> "im tired"), so Eidith handles sloppy typing and
   speech-to-text mistakes.
4. Grid search: try several model settings with cross-validation and
   keep the best one.
5. Test the best model on the hidden 20% it has never seen. This is
   the honest accuracy number.
6. Retrain on ALL the examples and save the model.

"All the examples" = intents.json + data/learned.json (sentences Eidith
learned while talking), so running this never erases what she learned.

Outputs: models/intent_model.joblib, models/best_settings.json,
reports/training_report.txt, reports/confusion_matrix.png (if matplotlib
is installed).

The learner (learner.py) and review.py use train_final_model() to retrain
quickly with the saved best settings, skipping the slow grid search.
"""
import json
import os
import re
from collections import Counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

import config
from storage import load_json, save_json

# Intents whose replies are built in code, so they may have an empty "replies" list
CODE_REPLY_INTENTS = {"name", "about_me"}

# Settings the grid search tries. Every combination is tested.
SETTINGS_TO_TRY = {
    "classifier__C": [10, 30, 100],                       # how strongly to fit the data
    "features__chars__ngram_range": [(2, 4), (2, 5)],     # size of character chunks
}


# ---------- 1. Load and check the data ----------

def load_intents():
    with open(config.INTENTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def check_intents(data):
    """Catch typos in intents.json before they cause weird bugs."""
    problems = []
    tags = [intent["tag"] for intent in data["intents"]]
    for tag, count in Counter(tags).items():
        if count > 1:
            problems.append(f"intent '{tag}' appears {count} times")

    owner = {}   # which intent each sentence belongs to
    for intent in data["intents"]:
        tag = intent["tag"]
        if len(intent["patterns"]) < 5:
            problems.append(f"'{tag}' needs at least 5 patterns")
        if not intent.get("replies") and tag not in CODE_REPLY_INTENTS:
            problems.append(f"'{tag}' has no replies")
        if not intent.get("description"):
            problems.append(f"'{tag}' has no description (used for 'did you mean...?')")
        follow_up = intent.get("follow_up")
        if follow_up and follow_up["yes"] not in tags:
            problems.append(f"'{tag}' follow-up points to unknown intent '{follow_up['yes']}'")
        for pattern in intent["patterns"]:
            key = pattern.lower().strip()
            if key in owner and owner[key] != tag:
                problems.append(f"'{pattern}' is in both '{owner[key]}' and '{tag}'")
            owner[key] = tag

    if problems:
        print("Problems in intents.json:")
        for problem in problems:
            print("  -", problem)
        raise SystemExit("Fix these and run train.py again.")


def get_examples(data):
    """Return two lists: sentences and their intent tags.
    Includes sentences learned in conversation (data/learned.json)."""
    sentences, tags = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(pattern)
            tags.append(intent["tag"])

    known_tags = {intent["tag"] for intent in data["intents"]}
    already = {s.lower() for s in sentences}
    for example in load_json(config.LEARNED_FILE, []):
        text, tag = example["text"], example["tag"]
        if tag in known_tags and text.lower() not in already:   # skip removed intents / duplicates
            sentences.append(text)
            tags.append(tag)
            already.add(text.lower())
    return sentences, tags


# ---------- 2. Augmentation ----------

def typo_versions(sentence):
    """Sloppy versions of a sentence, the way people type or Whisper writes."""
    versions = {
        sentence.replace("'", ""),                      # "i'm" -> "im", "what's" -> "whats"
        re.sub(r"\byou\b", "u", sentence),              # "you" -> "u"
        re.sub(r"\b(your|you're)\b", "ur", sentence),   # "your" -> "ur"
    }
    versions.discard(sentence)
    return list(versions)


def augment(sentences, tags):
    """Add typo versions. `groups` remembers which original each one came from."""
    new_sentences, new_tags, groups = [], [], []
    for i, (sentence, tag) in enumerate(zip(sentences, tags)):
        variants = [sentence] + (typo_versions(sentence) if config.AUGMENT else [])
        for variant in variants:
            new_sentences.append(variant)
            new_tags.append(tag)
            groups.append(i)
    return new_sentences, new_tags, groups


# ---------- 3. The model ----------

def build_model():
    """
    A pipeline of two steps:
    1. TF-IDF turns a sentence into numbers, two ways:
       - words and word pairs ("how are", "are you") capture meaning
       - character chunks ("hel", "ell", "llo") so typos still match
    2. Logistic regression learns which numbers go with which intent,
       and gives a probability for each intent.
    """
    words = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                            token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    return Pipeline([
        ("features", FeatureUnion([("words", words), ("chars", chars)])),
        ("classifier", LogisticRegression(C=10, max_iter=3000)),
    ])


def save_model(model):
    """Save to a temp file, then swap it in, so the model file is never half-written."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    temp = config.MODEL_FILE.with_suffix(".tmp")
    joblib.dump(model, temp)
    os.replace(temp, config.MODEL_FILE)


def load_best_settings():
    """Settings chosen by the last grid search (JSON stores tuples as lists)."""
    settings = load_json(config.BEST_SETTINGS_FILE, {})
    return {key: tuple(value) if isinstance(value, list) else value
            for key, value in settings.items()}


def train_final_model():
    """Train on ALL examples (+ typo versions) with the best known settings, and save.
    Takes a few seconds, so Eidith can do it in the background while talking."""
    sentences, tags = get_examples(load_intents())
    all_x, all_y, _ = augment(sentences, tags)
    model = build_model().set_params(**load_best_settings())
    model.fit(all_x, all_y)
    save_model(model)
    return model


def find_best_settings(sentences, tags, groups):
    """
    Grid search: train and score the model for every combination in
    SETTINGS_TO_TRY using cross-validation.
    StratifiedGroupKFold keeps a sentence and its typo versions in the same
    fold. Otherwise the model would be "tested" on a near-copy of a sentence
    it trained on, and the score would look better than it really is.
    """
    folds = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True,
                                 random_state=config.RANDOM_SEED)
    search = GridSearchCV(build_model(), SETTINGS_TO_TRY, cv=folds, n_jobs=-1)
    search.fit(sentences, tags, groups=groups)
    return search


# ---------- 4. Reporting ----------

def most_confused(tags, predictions, top=8):
    """List the intent pairs the model mixes up most often."""
    pairs = Counter((t, p) for t, p in zip(tags, predictions) if t != p)
    return pairs.most_common(top)


def save_confusion_chart(tags, predictions, labels):
    try:
        import matplotlib
        matplotlib.use("Agg")   # draw to a file, no window needed
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        print("(Install matplotlib to also get a confusion matrix chart.)")
        return

    matrix = confusion_matrix(tags, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(14, 14))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, xticks_rotation=90, colorbar=False, cmap="Blues")
    ax.set_title("Eidith: which intent was predicted for each true intent (test set)")
    fig.tight_layout()
    path = config.REPORTS_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved confusion matrix chart to {path}")


def main():
    data = load_intents()
    check_intents(data)
    sentences, tags = get_examples(data)
    print(f"Loaded {len(sentences)} example sentences across {len(set(tags))} intents.")

    # Hide 20% of the ORIGINAL sentences as a final test (before augmenting!)
    train_x, test_x, train_y, test_y = train_test_split(
        sentences, tags, test_size=config.TEST_SIZE, stratify=tags,
        random_state=config.RANDOM_SEED)
    aug_x, aug_y, groups = augment(train_x, train_y)
    print(f"Training on {len(aug_x)} sentences (with typo versions), testing on {len(test_x)}.")

    print("Searching for the best settings...")
    search = find_best_settings(aug_x, aug_y, groups)
    predictions = search.best_estimator_.predict(test_x)
    test_accuracy = accuracy_score(test_y, predictions)

    lines = [
        "=== Eidith training report ===",
        f"Examples: {len(sentences)} sentences, {len(set(tags))} intents",
        f"Best settings: {search.best_params_}",
        f"Cross-validation accuracy (training part): {search.best_score_:.1%}",
        f"TEST accuracy (sentences never seen in training): {test_accuracy:.1%}",
        "",
        "All settings tried:",
    ]
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        lines.append(f"  {score:.1%}  {params}")
    lines += ["", "Per-intent results on the test set:",
              classification_report(test_y, predictions, zero_division=0),
              "Most confused intent pairs (true -> predicted):"]
    for (true_tag, guess), count in most_confused(test_y, predictions):
        lines.append(f"  {true_tag} -> {guess}: {count}x")
    lines += ["", "Test sentences it got wrong:"]
    for sentence, true_tag, guess in zip(test_x, test_y, predictions):
        if true_tag != guess:
            lines.append(f"  '{sentence}'  ->  guessed {guess}, should be {true_tag}")

    report = "\n".join(lines)
    print("\n" + report)

    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "training_report.txt").write_text(report, encoding="utf-8")
    save_confusion_chart(test_y, predictions, labels=sorted(set(tags)))

    # Final model: best settings, trained on ALL examples (+ typo versions)
    config.MODELS_DIR.mkdir(exist_ok=True)
    save_json(config.BEST_SETTINGS_FILE, search.best_params_)
    train_final_model()
    print(f"\nSaved trained model to {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
