"""
train.py - teaches Eidith's brain using data/intents.json.

Run it again every time you edit intents.json:
    python train.py

Steps:
1. Check intents.json for mistakes (missing replies, bad follow-ups...).
2. Split the examples: 80% for training, 20% hidden away as a final test.
3. Augmentation: add extra versions of the training sentences:
   - typo versions ("i'm tired" -> "im tired")
   - synonym versions ("you're smart" -> "you're clever"), using the
     hand-written groups in data/word_meanings.json
4. Model comparison: try 5 different kinds of model, each with a few
   settings, using cross-validation, and keep the best one.
5. Test the winner on the hidden 20% it has never seen. This is the honest
   accuracy number.
6. Second-opinion check: measure how close real sentences and off-topic
   sentences are to the training examples, to choose MIN_CLOSENESS.
7. Retrain the winner on ALL the examples and save it.

"All the examples" = intents.json + learned.json (learned while talking)
+ every question in the knowledge files (as the "trivia" intent).

Outputs: models/intent_model.joblib, models/best_settings.json,
reports/training_report.txt, reports/confusion_matrix.png (if matplotlib
is installed).

The learner (learner.py) and review.py use train_final_model() to retrain
quickly with the saved best settings, skipping the slow comparison.
"""
import json
import os
import random
import re
import sys
from collections import Counter

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

import config
from features import MeaningFeatures, MeaningVectors
from storage import load_json, save_json

# Intents whose replies are built in code, so they may have an empty "replies" list
CODE_REPLY_INTENTS = {"name", "about_me", "riddle", "story", "would_you_rather", "tell_more", "why_question",
                      "change_topic", "repeat", "me_too", "creative", "how_i_work", "quiz", "conversation_recap",
                      "what_did_you_learn"}

# The 5 kinds of model we compare, and the settings tried for each.
# All of them learn from the same numbers (TF-IDF + meaning features).
CANDIDATE_MODELS = {
    # Draws dividing lines between intents; gives a probability for each
    "logistic_regression": (LogisticRegression(max_iter=3000), {"C": [10, 30]}),
    # Support vector machine: finds the dividing lines with the widest gaps.
    # "Calibrated" wraps it so it can also give probabilities.
    "svm": (CalibratedClassifierCV(LinearSVC(), cv=3), {"estimator__C": [0.3, 1.0]}),
    # Naive Bayes: counts how often each word appears in each intent.
    # (It only works with counts, which can't be negative, so it's skipped when
    # word vectors are on: their numbers can be negative.)
    "naive_bayes": (ComplementNB(), {"alpha": [0.1, 0.3]}),
    # k-nearest neighbors: finds the k most similar training sentences and lets them vote
    "nearest_neighbors": (KNeighborsClassifier(metric="cosine", weights="distance"), {"n_neighbors": [3, 7]}),
    # A small neural network: one hidden layer of 128 "neurons", trained by us
    "neural_network": (MLPClassifier(hidden_layer_sizes=(128,), max_iter=60, random_state=config.RANDOM_SEED),
                       {"alpha": [1e-3]}),
}

# Off-topic sentences, NOT in the training data, used to check the second
# opinion: a good MIN_CLOSENESS keeps real sentences and rejects these.
OFF_TOPIC_CHECK = [
    "who is the president of iraq", "how do i fix my car", "do cats dream", "what should i cook tonight",
    "my cat is sick", "can you fly", "who is the best football player", "i love the rain",
    "how much does a car cost", "what is quantum physics", "my brother is annoying", "the bus was late today",
    "i need new shoes", "should i buy an iphone", "how do i learn guitar", "where is the nearest hospital",
    "my phone is broken", "i watched a movie yesterday", "can you drive a car", "what's the price of gold",
    "how tall is messi", "i am going to the market", "my mom made dinner", "the internet is slow today",
    "what is the meaning of life",
]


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
        for expected in intent.get("expect_next", []):
            if expected not in tags:
                problems.append(f"'{tag}' expect_next has unknown intent '{expected}'")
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


def same_text(sentence):
    """'What's up?' and 'whats up' are the same sentence."""
    return re.sub(r"[^a-z0-9 ]", "", sentence.lower().replace("'", "")).strip()


# A guess between these is a harmless swap, not a real mistake: both replies fit
# ("you're the best!" -> thanks or compliment). The report shows strict AND useful accuracy.
HARMLESS = [{"greeting", "how_are_you"}, {"thanks", "compliment"}, {"acknowledge", "yes"}, {"out_of_scope", "trivia"},
            {"school_life", "study"}, {"hobby", "sports"}, {"hobby", "music"}, {"hobby", "video_games"},
            {"hobby", "movies_tv"}, {"laugh", "teasing"}, {"insult", "teasing"}, {"senses", "music"},
            {"good_news", "mood_good"}, {"how_i_work", "compare_ai"}, {"tell_more", "yes"}]


def useful_accuracy(true_tags, guesses):
    return float(np.mean([t == g or {t, g} in HARMLESS for t, g in zip(true_tags, guesses)]))


def lesson_weights(sentences):
    """Sentences people taught Eidith count more than one ordinary example
    (config.LESSON_WEIGHT): one lesson among 8,000 examples would barely change anything."""
    lessons = {same_text(e["text"]) for e in load_json(config.LEARNED_FILE, [])}
    return [config.LESSON_WEIGHT if same_text(s) in lessons else 1.0 for s in sentences]


def get_examples(data):
    """Return two lists: sentences and their intent tags.
    Includes trivia questions and sentences learned in conversation."""
    sentences, tags = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(pattern)
            tags.append(intent["tag"])

    known_tags = {intent["tag"] for intent in data["intents"]}
    # (compared without punctuation: "what's up" in a dataset is a copy of our "whats up",
    #  and our own label wins, so the same words never teach two different intents)
    already = {same_text(s) for s in sentences}

    # Every trivia question Eidith can answer is also an example of the
    # "trivia" intent, so the classifier learns what a trivia question LOOKS
    # like ("what is the X", "who invented X") and doesn't mistake "what is
    # the moon" for "what is the time".
    trivia = load_json(config.KNOWLEDGE_FILE, []) + load_json(config.TAUGHT_KNOWLEDGE_FILE, [])
    for entry in trivia:
        for question in entry["questions"]:
            if same_text(question) not in already:
                sentences.append(question)
                tags.append("trivia")
                already.add(same_text(question))
    # Human-written sentences from the CLINC150 dataset (tools/import_clinc.py),
    # then sentences learned in conversation (learned.json)
    clinc = load_json(config.CLINC_FILE, {}).get("examples", [])
    for example in clinc + load_json(config.LEARNED_FILE, []):
        text, tag = example["text"], example["tag"]
        if tag in known_tags and same_text(text) not in already:   # skip removed intents / duplicates
            sentences.append(text)
            tags.append(tag)
            already.add(same_text(text))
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


def synonym_versions(sentence, groups, rng, limit=2):
    """'you're smart' -> ["you're clever", "you're genius"] using the synonym groups."""
    versions = []
    for group in groups:
        for word in group:
            if re.search(rf"\b{word}\b", sentence):
                others = [w for w in group if w != word]
                for other in rng.sample(others, min(limit, len(others))):
                    versions.append(re.sub(rf"\b{word}\b", other, sentence))
                break
    return versions[:limit]


def augment(sentences, tags):
    """Add typo and synonym versions. `groups` remembers which original each
    one came from, so cross-validation keeps them together."""
    synonyms = load_json(config.WORD_MEANINGS_FILE, {}).get("synonyms", [])
    rng = random.Random(config.RANDOM_SEED)
    new_sentences, new_tags, groups = [], [], []
    for i, (sentence, tag) in enumerate(zip(sentences, tags)):
        variants = [sentence]
        if config.AUGMENT:
            variants += typo_versions(sentence) + synonym_versions(sentence, synonyms, rng)
        for variant in dict.fromkeys(variants):   # drop duplicates, keep order
            new_sentences.append(variant)
            new_tags.append(tag)
            groups.append(i)
    return new_sentences, new_tags, groups


# ---------- 3. The model ----------

def build_model(model_name="logistic_regression", params=None):
    """
    A pipeline of two steps:
    1. Features: turn a sentence into numbers, three ways:
       - words and word pairs ("how are", "are you"), TF-IDF weighted
       - character chunks ("hel", "ell", "llo"), so typos still match
       - meaning: how many positive / negative words (features.py)
    2. A classifier (one of CANDIDATE_MODELS) learns which numbers go with
       which intent, and gives a probability for each intent.
    """
    words = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                            token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    parts = [("words", words), ("chars", chars), ("meaning", MeaningFeatures())]
    if config.USE_WORD_VECTORS:
        parts.append(("vectors", MeaningVectors()))   # learned word meanings (FastText)
    classifier = clone(CANDIDATE_MODELS[model_name][0]).set_params(**(params or {}))
    return Pipeline([("features", FeatureUnion(parts)), ("classifier", classifier)])


def candidate_models():
    """The models to compare (Naive Bayes can't use word vectors: negative numbers)."""
    if config.USE_WORD_VECTORS:
        return {k: v for k, v in CANDIDATE_MODELS.items() if k != "naive_bayes"}
    return CANDIDATE_MODELS


def save_model(model):
    """Save to a temp file, then swap it in, so the model file is never half-written."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    temp = config.MODEL_FILE.with_suffix(".tmp")
    joblib.dump(model, temp)
    os.replace(temp, config.MODEL_FILE)


def load_best_settings():
    """The model kind + settings chosen by the last comparison."""
    settings = load_json(config.BEST_SETTINGS_FILE, {})
    if "model" not in settings:      # old format, or no comparison run yet
        return "logistic_regression", {"C": settings.get("classifier__C", 10)}
    return settings["model"], settings["params"]


def train_final_model():
    """Train on ALL examples (+ augmented versions) with the best known model, and save.
    Fast enough that Eidith can do it in the background while talking."""
    sentences, tags = get_examples(load_intents())
    all_x, all_y, groups = augment(sentences, tags)
    weights = lesson_weights(sentences)
    model = build_model(*load_best_settings())
    try:
        model.fit(all_x, all_y, classifier__sample_weight=[weights[g] for g in groups])
    except TypeError:                     # a model kind without sample weights (the neural network)
        model.fit(all_x, all_y)
    save_model(model)
    return model


def compare_models(sentences, tags, groups):
    """
    Try every model in CANDIDATE_MODELS with each of its settings, using
    5-fold cross-validation. StratifiedGroupKFold keeps a sentence and its
    augmented versions in the same fold; otherwise the model would be
    "tested" on near-copies of sentences it trained on.
    """
    grid = []
    for name, (model, settings) in candidate_models().items():
        grid.append({"classifier": [model], **{f"classifier__{k}": v for k, v in settings.items()}})
    folds = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    # Half the CPU threads = the real cores on most laptops; more just fight for the same cores
    search = GridSearchCV(build_model(), grid, cv=folds, n_jobs=max(1, (os.cpu_count() or 2) // 2))
    search.fit(sentences, tags, groups=groups)
    return search


def model_name_of(classifier):
    for name, (model, _) in CANDIDATE_MODELS.items():
        if type(model) is type(classifier):
            return name
    return type(classifier).__name__


# ---------- 4. Second-opinion check ----------

def closeness_features(model):
    """The part of the model's features used for the second opinion: words and
    letter chunks only. Meaning vectors make EVERY sentence look a bit similar
    to something, which let more off-topic messages through (measured: 3% -> 5%)."""
    parts = model.named_steps["features"].transformer_list
    return FeatureUnion([(name, part) for name, part in parts if name in ("words", "chars")])


def closeness(model, examples, sentences):
    """For each sentence: similarity to the MOST similar training example (0..1)."""
    features = closeness_features(model)
    return cosine_similarity(features.transform(sentences), features.transform(examples)).max(axis=1)


# ---------- 5. Reporting ----------

def most_confused(tags, predictions, top=8):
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
    fig, ax = plt.subplots(figsize=(15, 15))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, xticks_rotation=90, colorbar=False, cmap="Blues")
    ax.set_title("Eidith: which intent was predicted for each true intent (test set)")
    fig.tight_layout()
    path = config.REPORTS_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved confusion matrix chart to {path}")


def main():
    # Windows consoles can't show some characters (like emoji in the training
    # sentences): print a "?" instead of crashing after minutes of training
    sys.stdout.reconfigure(errors="replace")
    data = load_intents()
    check_intents(data)
    sentences, tags = get_examples(data)
    print(f"Loaded {len(sentences)} example sentences across {len(set(tags))} intents.")

    # Hide 20% of the ORIGINAL sentences as a final test (before augmenting!)
    train_x, test_x, train_y, test_y = train_test_split(
        sentences, tags, test_size=config.TEST_SIZE, stratify=tags, random_state=config.RANDOM_SEED)
    aug_x, aug_y, groups = augment(train_x, train_y)
    print(f"Training on {len(aug_x)} sentences (with typo + synonym versions), testing on {len(test_x)}.")

    print(f"Comparing {len(candidate_models())} kinds of model (this takes several minutes)...")
    search = compare_models(aug_x, aug_y, groups)
    best = search.best_estimator_
    predictions = best.predict(test_x)
    test_accuracy = accuracy_score(test_y, predictions)

    winner = model_name_of(search.best_params_["classifier"])
    winner_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items() if k != "classifier"}

    # Best cross-validation score for each kind of model
    per_model = {}
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        name = model_name_of(params["classifier"])
        settings = {k.replace("classifier__", ""): v for k, v in params.items() if k != "classifier"}
        if score > per_model.get(name, (0, None))[0]:
            per_model[name] = (score, settings)

    # Second opinion: with the brain's rule, how many real (test) sentences get
    # answered right / wrong, and how many off-topic ones slip through?
    # Off-topic test set: our 25 + CLINC's held-out out-of-scope sentences (never trained on)
    off_topic = OFF_TOPIC_CHECK + load_json(config.CLINC_FILE, {}).get("off_topic_test", [])
    real = closeness(best, train_x, test_x)
    off = closeness(best, train_x, off_topic)
    real_conf = best.predict_proba(test_x).max(axis=1)
    off_conf = best.predict_proba(off_topic).max(axis=1)
    # A "trivia" guess can't give a wrong answer (the knowledge base double-checks it),
    # and "out_of_scope" is exactly the right answer for an off-topic message
    off_not_trivia = ~np.isin(best.predict(off_topic), ["trivia", "out_of_scope"])
    correct = predictions == np.array(test_y)

    def trusted(conf, close, min_closeness):
        return (conf >= config.TRUST_CONFIDENCE) | ((conf >= config.CONFIDENCE_THRESHOLD) & (close >= min_closeness))

    lines = [
        "=== Eidith training report ===",
        f"Examples: {len(sentences)} sentences, {len(set(tags))} intents",
        "",
        "Model comparison (cross-validation accuracy, best setting of each):",
    ]
    for name, (score, settings) in sorted(per_model.items(), key=lambda kv: -kv[1][0]):
        mark = "  <- WINNER" if name == winner else ""
        lines.append(f"  {score:.1%}  {name:20s} {settings}{mark}")
    lines += [
        "",
        f"TEST accuracy of the winner (sentences never seen in training): {test_accuracy:.1%}",
        f"  useful accuracy (harmless swaps like greeting <-> how_are_you not counted as mistakes): "
        f"{useful_accuracy(test_y, predictions):.1%}",
        "",
        "Second opinion (closeness = similarity to the nearest training example):",
        f"  real test sentences: median closeness {np.median(real):.2f}",
        f"  off-topic sentences: median closeness {np.median(off):.2f}",
        f"  Rule: trust if confidence >= {config.TRUST_CONFIDENCE}, or confidence >= "
        f"{config.CONFIDENCE_THRESHOLD} AND closeness >= MIN_CLOSENESS",
        "  MIN_CLOSENESS -> real: answered right / answered wrong / not answered"
        f" | off-topic answered with a wrong intent ({len(off_topic)} sentences;"
        " 'trivia' and 'out_of_scope' answers count as correct)",
    ]
    for threshold in (0.0, 0.45, 0.50, 0.55, 0.60, 0.65):
        ok = trusted(real_conf, real, threshold)
        off_answered = trusted(off_conf, off, threshold) & off_not_trivia
        mark = "  <- config.py" if abs(threshold - config.MIN_CLOSENESS) < 1e-9 else ""
        lines.append(f"    {threshold:.2f}  ->  {np.mean(ok & correct):.0%} / {np.mean(ok & ~correct):.0%} / "
                     f"{np.mean(~ok):.0%}  |  {np.mean(off_answered):.0%}{mark}")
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
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "training_report.txt").write_text(report, encoding="utf-8")   # save first
    print("\n" + report)
    save_confusion_chart(test_y, predictions, labels=sorted(set(tags)))

    # Final model: the winner, trained on ALL examples (+ augmented versions)
    config.MODELS_DIR.mkdir(exist_ok=True)
    save_json(config.BEST_SETTINGS_FILE, {"model": winner, "params": winner_params})
    train_final_model()
    print(f"\nWinner: {winner}. Saved trained model to {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
