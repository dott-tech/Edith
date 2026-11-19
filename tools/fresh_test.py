"""
fresh_test.py - how well does Eidith understand sentences she has NEVER seen?

train.py's test score uses 20% of intents.json, so it changes every time the
data changes (new sentences = a different test). data/fresh_test.json is a
FIXED list of sentences written only for testing: it never goes into training.
That makes it fair for comparing two models: same questions, two students.

    python tools/fresh_test.py                      # the installed model
    python tools/fresh_test.py other_model.joblib   # any other model file
    python tools/fresh_test.py --reader             # classifier + reader averaged (like brain.py)
    python tools/fresh_test.py --topics             # the second test (data/fresh_test_topics.json)
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import joblib

import config
from train import HARMLESS, get_examples, load_intents, same_text

SAFETY = {"crisis", "inappropriate"}


def main():
    args = [a for a in sys.argv[1:] if a not in ("--topics", "--reader")]
    test_file = "fresh_test_topics.json" if "--topics" in sys.argv else "fresh_test.json"
    model_file = Path(args[0]) if args else config.MODEL_FILE
    tests = json.load(open(config.DATA_DIR / test_file, encoding="utf-8"))["tests"]
    trained = {same_text(s) for s in get_examples(load_intents())[0]}
    leaked = [s for s, _ in tests if same_text(s) in trained]
    if leaked:
        print(f"WARNING: {len(leaked)} test sentences are also training sentences (not a fair test): {leaked}")

    model = joblib.load(model_file)
    sentences, truth = [s for s, _ in tests], [t for _, t in tests]
    guesses = model.predict(sentences)
    if "--reader" in sys.argv:                  # the reader's opinion averaged in, as brain.py does
        from reader import Reader, combine
        reader = Reader()
        probs = [combine(p, reader.aligned(s, model.classes_), model.classes_, config.READER_WEIGHT)
                 for s, p in zip(sentences, model.predict_proba(sentences))]
        guesses = [model.classes_[p.argmax()] for p in probs]
        model_file = Path(f"{model_file.name} + {config.READER_FILE.name}")
    right = [t == g for t, g in zip(truth, guesses)]
    useful = [t == g or {t, g} in HARMLESS for t, g in zip(truth, guesses)]
    safety = [r for r, t in zip(right, truth) if t in SAFETY]
    print(f"Model: {model_file.name}, test: {test_file}")
    print(f"Fresh test: {sum(right)}/{len(tests)} right ({sum(right) / len(tests):.1%}), "
          f"useful {sum(useful) / len(tests):.1%}, safety intents {sum(safety)}/{len(safety)}")
    missed = Counter(t for t, r in zip(truth, right) if not r)
    print("Missed most:", ", ".join(f"{t} {n}" for t, n in missed.most_common(10)) or "nothing")
    for (s, t), g, r in zip(tests, guesses, right):
        if not r:
            print(f"  {s!r}: wanted {t}, got {g}")


if __name__ == "__main__":
    main()
