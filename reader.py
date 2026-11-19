"""
reader.py - the READER: Eidith's own GPT, fine-tuned to understand what you mean.

The intent classifier (train.py) reads a message as a bag of words and
character chunks. It never sees word ORDER or what Eidith said just before.
The reader starts from her big GPT (gpt.py, 20 million numbers that already
learned how conversations go, from millions of sentences) and adds ONE small
layer on top: from the GPT's understanding of

    <msg> [what she said before <ctx>] your message <rep>

to a score for each of her intents. Then it's trained a little more on the
same example sentences as the classifier (tools/train_reader.py). This is how
the first GPT paper (OpenAI, 2018) used a GPT for understanding: pre-train on
lots of text, then fine-tune with a small extra layer.

brain.py uses it as a second opinion: the classifier's and the reader's
probabilities are averaged (config.READER_WEIGHT). Two different ways of
reading make fewer mistakes together than either one alone.
"""
import numpy as np

import config
from gpt import CTX, MSG, REP, UNK, tokenize

try:
    import torch
    import torch.nn as nn
    from gpt import TinyGPT, pick_device
except ImportError:              # no PyTorch: Eidith works without the reader
    torch = None

if torch is not None:

    class IntentReader(nn.Module):
        """The GPT + one extra layer: understanding -> a score per intent."""

        def __init__(self, gpt_settings, intents):
            super().__init__()
            self.gpt = TinyGPT(**gpt_settings)
            self.drop = nn.Dropout(0.1)
            self.intent_scores = nn.Linear(gpt_settings["size"], intents)

        def forward(self, tokens, last):
            """tokens: a batch of prompts (padded at the end); last: where each one's <rep> is.
            The <rep> position has seen the whole prompt (attention only looks back)."""
            understood = self.gpt.features(tokens)
            at_rep = understood[torch.arange(tokens.shape[0], device=tokens.device), last]
            return self.intent_scores(self.drop(at_rep))


CAREFUL = {"crisis"}     # averaging may never make these weaker than the classifier said


def combine(classifier_probs, reader_probs, classes, weight):
    """Average the classifier's and the reader's probabilities (weight = the reader's share).
    Safety first: for a crisis, the averaging may never make her LESS careful than the
    classifier alone (measured: "i cut my arm again last night" got weaker when averaged).
    Not "the more worried one wins": the reader alone was 42% sure "my lecturer explains
    so badly" is a crisis, a false alarm."""
    mixed = (1 - weight) * classifier_probs + weight * reader_probs
    for i, tag in enumerate(classes):
        if tag in CAREFUL:
            mixed[i] = max(mixed[i], classifier_probs[i])
    return mixed / mixed.sum()


def encode(index, message, before=None):
    """Same prompt as gpt.py: <msg> [before <ctx>] message <rep>, as word numbers."""
    words = lambda text, limit: [index.get(t, UNK) for t in tokenize(text)][-limit:]
    earlier = words(before, 12) + [CTX] if before else []
    return [MSG] + earlier + words(message, 24) + [REP]


class Reader:
    """Loads models/reader.pt and reads messages. ready=False if it's missing."""

    def __init__(self, path=None):
        path = path or config.READER_FILE
        self.ready = torch is not None and path.exists()
        if not self.ready:
            return
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab = saved["vocab"]
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.classes = list(saved["classes"])
        self.model = IntentReader(saved["settings"], len(self.classes))
        self.model.load_state_dict(saved["weights"])
        self.device = pick_device()
        self.model.to(self.device).eval()

    def predict_proba(self, text, before=None):
        """Probability of each intent (in the order of self.classes)."""
        tokens = encode(self.index, text, before)
        with torch.no_grad():
            scores = self.model(torch.tensor([tokens], device=self.device),
                                torch.tensor([len(tokens) - 1], device=self.device))[0]
        return torch.softmax(scores, dim=-1).cpu().numpy().astype(np.float64)

    def aligned(self, text, classes, before=None):
        """Probabilities in the order of another model's `classes` (the classifier's)."""
        probabilities = dict(zip(self.classes, self.predict_proba(text, before)))
        out = np.array([probabilities.get(c, 0.0) for c in classes])
        return out / out.sum() if out.sum() > 0 else out
