"""
train_word_vectors.py - teach Eidith what words MEAN (FastText, trained by you).

    python tools/train_word_vectors.py

The idea ("you know a word by the company it keeps"): the model reads
millions of sentences and, for every word, practices guessing the words
around it. Words used in similar places ("20 years OLD" / "at the AGE of
20") end up with similar vectors (lists of 100 numbers).

FastText also learns vectors for letter chunks ("vib", "ibe"), so it can
make a good guess for words it never saw, and for typos ("whats", "ur").

Text it learns from (download with tools/download_datasets.py):
- text8: 17M words of Wikipedia (formal words, facts)
- DailyDialog: 1.2M words of everyday conversations (casual words)
- PersonaChat + EmpatheticDialogues: ~3M more words of real chat
  (added later: the casual words, feelings and slang people actually use)
- CLINC150 + Eidith's own intents/knowledge (how people talk to robots)
The small conversational sets are repeated, so the casual words aren't
drowned out by the encyclopedia.

Output: models/word_vectors.model (+ .npy files), about 70 MB.
Takes several minutes on a laptop CPU.
"""
import gzip
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from storage import load_json

VECTOR_SIZE = 100     # numbers per word
WINDOW = 5            # how many neighbors on each side count as "company"
MIN_COUNT = 5         # ignore words seen fewer times than this
EPOCHS = 5            # passes over all the text
BUCKET = 100_000      # slots for letter-chunk vectors (gensim's default 2,000,000 would use ~800 MB)
CASUAL_REPEAT = 3     # repeat the small conversational texts this many times


def tokenize(text):
    """Same rule as features.py: lowercase words, apostrophes removed ("i'm" -> "im")."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))


def text8_sentences():
    """text8 is one huge line of words. Cut it into 1,000-word pieces."""
    with gzip.open(config.EXTERNAL_DIR / "text8" / "text8.gz", "rt", encoding="utf-8") as f:
        words = f.read().split()
    for i in range(0, len(words), 1000):
        yield words[i:i + 1000]


def casual_sentences():
    """DailyDialog + PersonaChat + EmpatheticDialogues + CLINC + Eidith's own sentences."""
    from build_replies import pairs_empathetic, pairs_personachat
    seen = set()
    for source in (pairs_personachat, pairs_empathetic):
        for message, reply, _ in source():
            for text in (message, reply):
                text = text.replace("_comma_", ",")
                if text not in seen:              # each turn once (pairs share turns)
                    seen.add(text)
                    yield tokenize(text)
    dialogs = json.loads(zipfile.ZipFile(config.EXTERNAL_DIR / "dailydialog" / "data.zip").read("data/dialogues.json"))
    for dialog in dialogs:
        for turn in dialog["turns"]:
            yield tokenize(turn["utterance"])
    clinc = json.loads((config.EXTERNAL_DIR / "clinc150" / "data_full.json").read_text(encoding="utf-8"))
    for split in clinc.values():
        for text, _ in split:
            yield tokenize(text)
    intents = json.loads(config.INTENTS_FILE.read_text(encoding="utf-8"))
    for intent in intents["intents"]:
        for text in intent["patterns"] + intent.get("replies", []):
            yield tokenize(text)
    for entry in load_json(config.KNOWLEDGE_FILE, []):
        for text in entry["questions"] + [entry["answer"]]:
            yield tokenize(text)


def export(wv):
    """Save ONLY the finished vectors, as plain numpy files (see features.WordVectors).
    gensim's own format recomputes every vector when loading (6-13 s); this
    opens in a fraction of a second and doesn't need gensim at all."""
    import numpy as np
    folder = config.WORD_VECTORS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", wv.vectors.astype(np.float32))         # one row per known word
    np.save(folder / "ngrams.npy", wv.vectors_ngrams.astype(np.float32))   # one row per letter-chunk slot
    (folder / "vocab.json").write_text(json.dumps(wv.index_to_key), encoding="utf-8")
    (folder / "info.json").write_text(json.dumps(
        {"min_n": wv.min_n, "max_n": wv.max_n, "buckets": wv.bucket}), encoding="utf-8")


def main():
    from gensim.models import FastText

    start = time.time()
    print("Reading text...")
    casual = [s for s in casual_sentences() if s]
    corpus = list(text8_sentences()) + casual * CASUAL_REPEAT
    words = sum(len(s) for s in corpus)
    print(f"  {len(corpus):,} pieces of text, {words:,} words")

    print(f"Training FastText on {os.cpu_count()} CPU threads (several minutes)...")
    model = FastText(vector_size=VECTOR_SIZE, window=WINDOW, min_count=MIN_COUNT, bucket=BUCKET,
                     min_n=3, max_n=5, sg=1, workers=os.cpu_count(), seed=config.RANDOM_SEED)
    model.build_vocab(corpus_iterable=corpus)
    model.train(corpus_iterable=corpus, total_examples=len(corpus), epochs=EPOCHS)

    export(model.wv)
    size = sum(p.stat().st_size for p in config.WORD_VECTORS_DIR.iterdir())
    print(f"Saved {len(model.wv):,} words to {config.WORD_VECTORS_DIR} ({size / 1e6:.0f} MB) "
          f"in {(time.time() - start) / 60:.1f} min")

    print("\nSanity check - most similar words:")
    for word in ["age", "old", "vibe", "smart", "tired", "joke", "moon", "hungry"]:
        similar = ", ".join(w for w, _ in model.wv.most_similar(word, topn=5))
        print(f"  {word:8s} -> {similar}")


if __name__ == "__main__":
    main()
