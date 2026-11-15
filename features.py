"""
features.py - hand-made features that give the brain a bit of word MEANING.

TF-IDF only knows words it saw in training. If "broken" never appeared,
"you're broken" looks just like "you're brilliant" (both: "you're" + unknown).
This feature counts positive and negative words from a hand-written list
(data/word_meanings.json), so the classifier can learn "negative words
about Eidith = insult" even for words that weren't in its training sentences.

Negation flips the meaning: "not good" counts as negative, "not bad" as positive.
"""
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
