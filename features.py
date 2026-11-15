"""
features.py - features that give the brain word MEANING.

1. MeaningFeatures (hand-made): counts positive / negative words.
2. MeaningVectors (learned): the average FastText word vector of the
   sentence, from tools/train_word_vectors.py.

--- 1. Positive / negative words ---

TF-IDF only knows words it saw in training. If "broken" never appeared,
"you're broken" looks just like "you're brilliant" (both: "you're" + unknown).
This feature counts positive and negative words from a hand-written list
(data/word_meanings.json), so the classifier can learn "negative words
about Eidith = insult" even for words that weren't in its training sentences.

Negation flips the meaning: "not good" counts as negative, "not bad" as positive.
"""
import json
import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

import config
from storage import load_json

WORDS = re.compile(r"[a-z']+")


class MeaningFeatures(BaseEstimator, TransformerMixin):
    """Turns each sentence into 2 numbers: how positive, and how negative it is."""

    def fit(self, sentences, tags=None):
        meanings = load_json(config.WORD_MEANINGS_FILE, {})
        self.positive_ = set(meanings.get("positive", []))
        self.negative_ = set(meanings.get("negative", []))
        self.negations_ = set(meanings.get("negations", []))
        return self

    def transform(self, sentences):
        rows = [self._score(s) for s in sentences]
        return csr_matrix(np.array(rows, dtype=np.float64))

    def _score(self, sentence):
        positive = negative = 0
        words = WORDS.findall(sentence.lower())
        for i, word in enumerate(words):
            flipped = any(w in self.negations_ for w in words[max(0, i - 2):i])   # "not (so) good"
            if word in self.positive_:
                negative, positive = (negative + 1, positive) if flipped else (negative, positive + 1)
            elif word in self.negative_:
                positive, negative = (positive + 1, negative) if flipped else (positive, negative + 1)
        return [min(positive, 2) / 2, min(negative, 2) / 2]   # 0, 0.5 or 1


# --- 2. Learned word meanings (FastText vectors) ---

_word_vectors = None   # loaded once, shared by everything (never copied into the model file)


def tokenize(text):
    """Same rule as tools/train_word_vectors.py: lowercase, apostrophes removed."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))


def ngram_hash(chunk):
    """FastText's hash for a letter chunk (FNV-1a, 32-bit), exactly like gensim's
    ft_hash_bytes. Written here so Eidith doesn't need gensim while running."""
    h = 2166136261
    for byte in chunk:
        if byte > 127:
            byte -= 256          # FastText treats bytes as signed numbers
        h = ((h ^ (byte & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def letter_chunks(word, min_n, max_n):
    """'vibe' -> '<vi', 'vib', 'ibe', 'be>', '<vib', ... (the < > mark start and end)."""
    marked = f"<{word}>"
    return [marked[i:i + n].encode("utf-8")
            for n in range(min_n, max_n + 1) for i in range(len(marked) - n + 1)]


class WordVectors:
    """
    The word meanings trained by tools/train_word_vectors.py, stored as plain
    numpy files. Known words: read from a table. Unknown words (new words,
    typos): average the vectors of their letter chunks, like FastText does.
    mmap_mode="r" opens the big files without reading them all, so loading
    takes a fraction of a second (gensim's own format took 6-13 s).
    """

    def __init__(self, folder):
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        self.min_n, self.max_n, self.buckets = info["min_n"], info["max_n"], info["buckets"]
        words = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.index = {word: i for i, word in enumerate(words)}
        self.vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        self.ngrams = np.load(folder / "ngrams.npy", mmap_mode="r")
        self.vector_size = self.vectors.shape[1]

    def __getitem__(self, word):
        if word in self.index:
            return np.asarray(self.vectors[self.index[word]])
        rows = [ngram_hash(chunk) % self.buckets for chunk in letter_chunks(word, self.min_n, self.max_n)]
        return np.asarray(self.ngrams[rows]).mean(axis=0)


def word_vectors():
    """Load the word vectors the first time they're needed, then share them."""
    global _word_vectors
    if _word_vectors is None:
        if not (config.WORD_VECTORS_DIR / "info.json").exists():
            raise SystemExit("Word vectors missing. Run: python tools/train_word_vectors.py\n"
                             "(or set USE_WORD_VECTORS = False in config.py and run train.py)")
        _word_vectors = WordVectors(config.WORD_VECTORS_DIR)
    return _word_vectors


class MeaningVectors(BaseEstimator, TransformerMixin):
    """
    Sentence -> one vector of 100 numbers describing its meaning: the average
    of its word vectors. "whats ur age" and "how old are you" share no words,
    but their meaning vectors point in a similar direction.
    """

    def fit(self, sentences, tags=None):
        return self

    def transform(self, sentences):
        vectors = word_vectors()
        rows = np.zeros((len(sentences), vectors.vector_size))
        for i, sentence in enumerate(sentences):
            words = tokenize(sentence)
            if not words:
                continue
            word_vecs = np.array([vectors[w] for w in words])   # FastText guesses unknown words too
            word_vecs /= np.linalg.norm(word_vecs, axis=1, keepdims=True) + 1e-9
            mean = word_vecs.mean(axis=0)
            rows[i] = mean / (np.linalg.norm(mean) + 1e-9)       # length 1, like the TF-IDF parts
        return csr_matrix(rows)
