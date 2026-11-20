"""
gpt.py - Eidith's own tiny language model (a small GPT), trained by you.

What it is: a "Generative Pre-trained Transformer", the same KIND of model as
ChatGPT, but about 100,000 times smaller (~1.6 million numbers instead of
hundreds of billions). Trained on your laptop by tools/train_gpt.py on
~300,000 real conversation turns, written like:

    <msg> i lost my wallet <rep> oh no ! did you find it ? <end>

It learns one thing: given the words so far, how likely is each next word?

Eidith uses that in two ways:
1. JUDGE: how natural is this reply to this message? We compare
   P(reply | message) with P(reply | no message). If the message makes the
   reply much MORE likely, the reply fits ("relevance"). Generic replies
   ("that's nice") fit anything, so they don't get a high relevance score.
2. CREATIVE MODE: write a brand-new reply, one word at a time, by sampling
   likely next words. At this size the results are often odd, so Eidith
   only says them when a quality filter passes them.

How the model works (one "block", repeated 4 times):
- each word becomes a vector of 128 numbers (an embedding), plus its position
- ATTENTION: every word looks back at earlier words and mixes in what's
  relevant ("it" looks at "wallet")
- a small neural network (MLP) processes each word's vector
- at the end, scores for all 6,000 words in the vocabulary -> probabilities
"""
import math
import re

import config

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:          # PyTorch is optional: without it Eidith simply skips the GPT parts
    torch = None

PAD, UNK, MSG, REP, END, CTX = 0, 1, 2, 3, 4, 5
# <ctx> separates the earlier line from the message (only in models trained with --context)
SPECIAL = ["<pad>", "<unk>", "<msg>", "<rep>", "<end>", "<ctx>"]
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,!?;:]")


def pick_device():
    """config.DEVICE: "auto" = the graphics card if PyTorch can use one, else the CPU."""
    if torch is None:
        return None
    if config.DEVICE == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return config.DEVICE


def tokenize(text):
    """'Hi, how are you?' -> ['hi', ',', 'how', 'are', 'you', '?']"""
    return TOKEN.findall(text.lower())


def detokenize(tokens):
    """['oh', 'no', '!', 'did', 'you', 'find', 'it', '?'] -> 'Oh no! Did you find it?'"""
    text = " ".join(tokens)
    text = re.sub(r" ([.,!?;:])", r"\1", text)
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


if torch is not None:

    class Block(nn.Module):
        """One transformer block: attention (look back at earlier words) + MLP."""

        def __init__(self, size, heads, dropout):
            super().__init__()
            self.norm1 = nn.LayerNorm(size)
            self.attention = nn.Linear(size, 3 * size)      # queries, keys, values
            self.project = nn.Linear(size, size)
            self.norm2 = nn.LayerNorm(size)
            self.mlp = nn.Sequential(nn.Linear(size, 4 * size), nn.GELU(), nn.Linear(4 * size, size))
            self.drop = nn.Dropout(dropout)
            self.heads = heads

        def forward(self, x):
            batch, length, size = x.shape
            q, k, v = self.attention(self.norm1(x)).split(size, dim=2)
            # split into heads: each head can pay attention to different things
            q, k, v = (t.view(batch, length, self.heads, size // self.heads).transpose(1, 2) for t in (q, k, v))
            # is_causal=True: a word can only look at words BEFORE it (it can't peek at the answer)
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                   dropout_p=self.drop.p if self.training else 0.0)
            x = x + self.drop(self.project(mixed.transpose(1, 2).reshape(batch, length, size)))
            return x + self.drop(self.mlp(self.norm2(x)))

    class TinyGPT(nn.Module):
        def __init__(self, vocab_size, size=128, layers=4, heads=4, max_length=64, dropout=0.1):
            super().__init__()
            self.settings = dict(vocab_size=vocab_size, size=size, layers=layers, heads=heads,
                                 max_length=max_length, dropout=dropout)
            self.words = nn.Embedding(vocab_size, size)
            self.positions = nn.Embedding(max_length, size)
            self.blocks = nn.ModuleList(Block(size, heads, dropout) for _ in range(layers))
            self.norm = nn.LayerNorm(size)
            self.head = nn.Linear(size, vocab_size, bias=False)
            self.head.weight = self.words.weight          # same table for reading and writing words
            self.drop = nn.Dropout(dropout)

        def features(self, tokens):
            """What the model 'understood' at every position: a vector of `size` numbers,
            just before it turns into next-word scores. reader.py uses these to read intents."""
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            x = self.drop(self.words(tokens) + self.positions(positions))
            for block in self.blocks:
                x = block(x)
            return self.norm(x)

        def forward(self, tokens):
            return self.head(self.features(tokens))        # a score for every word, at every position


class Eidith_GPT:
    """Loads the trained model and offers judge() and write()."""

    def __init__(self, path=None):
        path = path or config.GPT_FILE           # (any size loads: the file says how big it is)
        self.ready = torch is not None and path.exists()
        if not self.ready:
            return
        self.device = pick_device()
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab = saved["vocab"]
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.model = TinyGPT(**saved["settings"])
        self.model.load_state_dict(saved["weights"])
        self.model.to(self.device).eval()
        self.max_length = saved["settings"]["max_length"]
        self.uses_context = saved.get("context", False)     # trained on "earlier line <ctx> message"?

    def encode(self, text, limit):
        return [self.index.get(t, UNK) for t in tokenize(text)][-limit:]

    def prompt(self, message, before=None):
        """<msg> [earlier line <ctx>] message <rep>: what the model sees before the reply."""
        earlier = self.encode(before, 12) + [CTX] if before and self.uses_context else []
        return [MSG] + earlier + self.encode(message, 24) + [REP]

    @torch.no_grad() if torch is not None else (lambda f: f)
    def log_prob(self, message, reply, before=None):
        """Average log-probability of the reply's words, given the message (higher = more natural)."""
        context = self.prompt(message, before)
        answer = self.encode(reply, 24) + [END]
        tokens = torch.tensor([context + answer], device=self.device)[:, -self.max_length:]
        logits = self.model(tokens[:, :-1])
        log_probs = F.log_softmax(logits, dim=-1)
        targets = tokens[:, 1:]
        picked = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)[0]
        return float(picked[-len(answer):].mean())

    @torch.no_grad() if torch is not None else (lambda f: f)
    def log_probs(self, message, replies, before=None):
        """log_prob for many replies at once: one batch through the model instead of one
        pass per reply (the graphics card does them all in parallel)."""
        context = self.prompt(message, before)
        rows, lengths = [], []
        for reply in replies:
            answer = self.encode(reply, 24) + [END]
            rows.append((context + answer)[-self.max_length:])
            lengths.append(len(answer))
        width = max(len(r) for r in rows)
        tokens = torch.full((len(rows), width), PAD, dtype=torch.long)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = torch.tensor(row)
        tokens = tokens.to(self.device)
        log_probs = F.log_softmax(self.model(tokens[:, :-1]), dim=-1)
        picked = log_probs.gather(2, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)
        out = []
        for i, row in enumerate(rows):            # the reply's words: the last `length` of this row
            end = len(row) - 1
            out.append(float(picked[i, end - lengths[i]:end].mean()))
        return out

    def judge_many(self, message, replies):
        """judge() for many replies at once: [fit, ...] (same numbers, much faster)."""
        if not replies:
            return []
        with_message = self.log_probs(message, replies)
        without = self.log_probs("", replies)
        return [w - wo for w, wo in zip(with_message, without)]

    def judge(self, message, reply, before=None):
        """How well does `reply` fit `message`? Returns (fit, fluency).
        fit = log P(reply | message) - log P(reply | nothing): positive means the
        message made this reply MORE likely, i.e. it's a reply TO this message.
        before: the earlier line of the conversation (used by --context models)."""
        with_message = self.log_prob(message, reply, before)
        without = self.log_prob("", reply)
        return with_message - without, with_message

    @torch.no_grad() if torch is not None else (lambda f: f)
    def write(self, message, temperature=0.8, top_k=40, max_words=25, before=None):
        """Write a new reply, one word at a time: pick among the likely next words."""
        tokens = self.prompt(message, before)
        out = []
        for _ in range(max_words):
            logits = self.model(torch.tensor([tokens[-self.max_length:]], device=self.device))[0, -1] / temperature
            logits[UNK] = logits[PAD] = logits[MSG] = logits[REP] = -math.inf
            if self.uses_context:
                logits[CTX] = -math.inf
            top = torch.topk(logits, top_k)
            choice = top.indices[torch.multinomial(F.softmax(top.values, dim=-1), 1)].item()
            if choice == END:
                break
            out.append(self.vocab[choice])
            tokens.append(choice)
        return detokenize(out)

    def write_best(self, message, accept, tries=None, before=None):
        """Creative mode: write several replies and keep the best one that `accept`
        allows (the safety + mood filter, in brain.py). Best = fits the message
        and reads naturally (fit + fluency). Returns None if none passed:
        at this size, roughly 1 in 3 sentences passes."""
        best, best_score = None, -math.inf
        for _ in range(tries or config.GPT_CREATIVE_TRIES):
            sentence = self.write(message, before=before)
            fit, fluency = self.judge(message, sentence, before)
            if fit < 0.1 or fluency < -3.8 or not accept(sentence):
                continue       # measured: below these, sentences are mostly random or broken
            if fit + fluency > best_score:
                best, best_score = sentence, fit + fluency
        return best
