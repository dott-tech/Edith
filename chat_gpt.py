"""
chat_gpt.py - Edith's own GPT, reading the WHOLE chat and writing several replies.

gpt.py's GPT reads at most 24 words of your message and 12 of what she said
before. This one starts from the same GPT (trained by you, nothing downloaded)
and is fine-tuned on whole conversations (tools/train_chat_gpt.py):

    <msg> i lost my dog <rep> oh no ! when ? <end> <msg> this morning <rep> ...

Two models, both copies of her GPT:
1. WRITER: reads the chat (up to 512 words/marks, the oldest turns drop out
   first) and writes many different replies to it.
2. PICKER: reads the chat + one reply and gives the reply a score. It was
   trained to prefer what a person really answered over wrong replies:
   replies from other chats, replies from another moment of the SAME chat
   (repeating herself), and replies the writer made up.

Every reply must pass the safety filter BEFORE the picker sees it, so a
strong score can never make an unsafe reply win.

THINKING (ChatGPT.think): she doesn't say the first thing she writes.
1. DRAFT: many replies to the whole chat.
2. CHECK: unsafe ones, the wrong mood and repeats are thrown out. Then two
   opinions: the picker's, and "does this reply need THIS chat?" (fit: a reply
   like "that's nice" is just as likely with no chat at all).
3. REWRITE: keep the openings of the best drafts, write new endings, and add
   completely new, more varied drafts. Check them all again.
4. STOP when a whole round finds nothing better, or when time is up.
5. SPEAK UP ONLY IF IT'S WORTH IT: the best draft must beat plain replies like
   "Tell me more about that." If it doesn't, she stays with her normal brain.
A GPT this small can't reason in words like a big chatbot. This is thinking as
a search: try, check, improve, compare. Every step is kept in `Thoughts`, so
you can see exactly why she said something.
"""
import math
import time
from dataclasses import dataclass, field

import config
from gpt import CTX, END, MSG, PAD, REP, UNK, detokenize, pick_device, tokenize, torch

MAX_LENGTH = 512        # words and marks of the chat she can read at once
MAX_REPLY = 28          # the longest reply she writes

THINK_SECONDS = 2.0     # no new round starts after this long
THINK_ROUNDS = 4        # and never more rounds than this
KEEP_BEST = 4           # the drafts that get rewritten in the next round
FIT_WEIGHT = 1.0        # how much "does it need this chat?" counts next to the picker
MIN_GAIN = 0.05         # less than this isn't "better": stop thinking
# Safe replies that fit almost anything. A draft must beat the best of these to be worth saying.
PLAIN_REPLIES = ("Tell me more about that.", "That sounds interesting.", "How do you feel about that?",
                 "Oh, I see. What happened next?")

WRITER_FILE = config.MODELS_DIR / "chat_gpt_writer.pt"
PICKER_FILE = config.MODELS_DIR / "chat_gpt_picker.pt"

if torch is not None:
    import torch.nn as nn
    import torch.nn.functional as F
    from gpt import TinyGPT

    class ChatModel(TinyGPT):
        """The same GPT with room for a whole chat, and one extra number per reply: its score."""

        def __init__(self, **settings):
            super().__init__(**settings)
            self.score = nn.Linear(settings["size"], 1)       # only the picker uses it

        def features(self, tokens, offset=None):
            """offset: where each row starts (training only). Most chats are short, so
            without it the later positions would hardly ever be trained."""
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            if offset is not None:
                positions = positions[None, :] + offset[:, None]
            x = self.drop(self.words(tokens) + self.positions(positions))
            for block in self.blocks:
                x = block(x)
            return self.norm(x)

        def scores(self, tokens, last):
            """One score per row: how strong is the reply that ends at `last`?"""
            understood = self.features(tokens)
            return self.score(understood[torch.arange(len(tokens), device=tokens.device), last]).squeeze(-1)


def turn_tokens(index, text, hers):
    """One turn as numbers. Hers: <rep> ... <end>. The other person's: <msg> ..."""
    words = [index.get(t, UNK) for t in tokenize(text)]
    return [REP] + words + [END] if hers else [MSG] + words


def chat_tokens(index, turns, room):
    """turns: [(text, hers), ...] -> numbers, whole turns, the NEWEST ones that fit in `room`."""
    out = []
    for text, hers in reversed(turns):
        turn = turn_tokens(index, text, hers)
        if len(out) + len(turn) > room:
            if not out:
                out = turn[:1] + turn[1:][-(room - 1):]       # one huge message: its end
            break
        out = turn + out
    return out


def pad_rows(rows, device):
    width = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (width - len(r)) for r in rows], device=device)


@dataclass
class Thoughts:
    """What happened while she was thinking (for the log, the tests and for showing people)."""
    reply: str = None                             # what she decided to say (None: nothing was good enough)
    score: float = None
    plain_score: float = None                     # what it had to beat
    rounds: int = 0
    seconds: float = 0.0
    drafts: int = 0                               # different replies she wrote
    refused: int = 0                              # thrown out by the checks
    best_by_round: list = field(default_factory=list)      # [(score, reply), ...]


class ChatGPT:
    """Loads the writer and the picker. ready=False if either file is missing."""

    def __init__(self, writer=None, picker=None):
        writer, picker = writer or WRITER_FILE, picker or PICKER_FILE
        self.ready = torch is not None and writer.exists() and picker.exists()
        if not self.ready:
            return
        self.device = pick_device()
        self.writer, self.vocab = self._load(writer)
        self.picker, vocab = self._load(picker)
        if vocab != self.vocab:                               # files from two different trainings
            self.ready = False
            return
        self.index = {word: i for i, word in enumerate(self.vocab)}

    def _load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model = ChatModel(**saved["settings"])
        model.load_state_dict(saved["weights"])
        return model.to(self.device).eval(), saved["vocab"]

    def write_many(self, turns, count=16, temperature=0.8, top_k=40):
        """Write `count` different replies to the chat, all at the same time."""
        with torch.no_grad():
            context = chat_tokens(self.index, turns, MAX_LENGTH - MAX_REPLY - 2) + [REP]
            return write_batch(self.writer, self.vocab, [context] * count, temperature, top_k)

    def rank(self, turns, replies):
        """[(score, reply), ...], the strongest first."""
        if not replies:
            return []
        context = chat_tokens(self.index, turns, MAX_LENGTH - MAX_REPLY - 2)
        rows = [context + turn_tokens(self.index, reply, True)[:MAX_REPLY + 2] for reply in replies]
        with torch.no_grad():
            last = torch.tensor([len(r) - 1 for r in rows], device=self.device)
            scores = self.picker.scores(pad_rows(rows, self.device), last).tolist()
        return sorted(zip(scores, replies), reverse=True)

    def reply(self, turns, accept, count=16):
        """Write several replies, drop the ones `accept` refuses, return the strongest
        as (reply, score), or (None, None) if none passed."""
        said = {" ".join(tokenize(text)) for text, hers in turns if hers}
        options = [r for r in dict.fromkeys(self.write_many(turns, count))
                   if accept(r) and " ".join(tokenize(r)) not in said]      # never repeats herself
        ranked = self.rank(turns, options)
        return (ranked[0][1], ranked[0][0]) if ranked else (None, None)


    def _fits(self, context, replies):
        """log P(reply | this chat) - log P(reply | an empty chat), per word: how much does
        this reply need THIS chat?"""
        answers = [turn_tokens(self.index, r, True)[:MAX_REPLY + 2] for r in replies]
        with_chat = self._log_probs(context, answers)
        without = self._log_probs([MSG], answers)
        return [w - wo for w, wo in zip(with_chat, without)]

    def _log_probs(self, context, answers):
        rows = [context + a for a in answers]
        tokens = pad_rows(rows, self.device)
        log_probs = F.log_softmax(self.writer.head(self.writer.features(tokens[:, :-1])).float(), dim=-1)
        picked = log_probs.gather(2, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)
        # picked[i, n] is about word n + 1, and the word after the context is <rep> (not one
        # she chose), so her words start at len(context)
        return [float(picked[i, len(context):len(row) - 1].mean()) for i, row in enumerate(rows)]

    def weigh(self, turns, replies, fit_weight=FIT_WEIGHT):
        """Both opinions together: [score, ...] in the same order as `replies`."""
        if not replies:
            return []
        with torch.no_grad():
            picks = {reply: score for score, reply in self.rank(turns, replies)}
            fits = self._fits(chat_tokens(self.index, turns, MAX_LENGTH - MAX_REPLY - 2), replies)
        return [picks[r] + fit_weight * f for r, f in zip(replies, fits)]

    def think(self, turns, accept, count=16, seconds=THINK_SECONDS, rounds=THINK_ROUNDS):
        """Draft, check, rewrite, compare (see the top of this file). Returns Thoughts.
        accept(reply) -> True if it's safe and the mood fits: refused drafts are never scored."""
        start, thoughts = time.time(), Thoughts()
        said = {" ".join(tokenize(text)) for text, hers in turns if hers}
        seen, scored = set(), {}
        context = chat_tokens(self.index, turns, MAX_LENGTH - MAX_REPLY - 2) + [REP]
        thoughts.plain_score = max(self.weigh(turns, list(PLAIN_REPLIES)))
        best = -math.inf
        while thoughts.rounds < rounds and (not thoughts.rounds or time.time() - start < seconds):
            # Later rounds: half are new endings for the best drafts, half are new and more varied
            starts = [[] for _ in range(count)]
            if scored:
                top = sorted(scored, key=scored.get, reverse=True)[:KEEP_BEST]
                for i in range(count // 2):
                    words = [self.index[t] for t in tokenize(top[i % len(top)]) if t in self.index]
                    starts[i] = words[:max(1, min(6, len(words) // 2))]
            with torch.no_grad():
                new = write_batch(self.writer, self.vocab, [context] * count,
                                  temperature=0.7 + 0.1 * thoughts.rounds, starts=starts)
            thoughts.rounds += 1
            new = [r for r in dict.fromkeys(new) if r and r not in seen]
            seen.update(new)
            good = [r for r in new if " ".join(tokenize(r)) not in said and accept(r)]
            thoughts.drafts += len(new)
            thoughts.refused += len(new) - len(good)
            scored.update(zip(good, self.weigh(turns, good)))
            if not scored:
                continue                              # nothing passed yet: try again
            reply = max(scored, key=scored.get)
            thoughts.best_by_round.append((scored[reply], reply))
            if scored[reply] < best + MIN_GAIN:
                break                                 # a whole round found nothing better
            best = scored[reply]
        if scored:
            reply = max(scored, key=scored.get)
            thoughts.score = scored[reply]
            if thoughts.score > thoughts.plain_score:
                thoughts.reply = reply
        thoughts.seconds = time.time() - start
        return thoughts


def write_batch(model, vocab, contexts, temperature=0.8, top_k=40, starts=None):
    """Write one reply for each context (a list of numbers ending in <rep>), in one batch.
    starts: the first words (numbers) of each reply, to write a new ending for a draft."""
    device = next(model.parameters()).device
    starts = starts or [[] for _ in contexts]
    rows = [list(c) + list(s) for c, s in zip(contexts, starts)]
    replies, open_rows = [[vocab[w] for w in s] for s in starts], set(range(len(rows)))
    for _ in range(MAX_REPLY - max(len(s) for s in starts)):
        last = torch.tensor([len(r) - 1 for r in rows], device=device)
        features = model.features(pad_rows(rows, device))
        logits = model.head(features[torch.arange(len(rows), device=device), last]).float() / temperature
        logits[:, [PAD, UNK, MSG, REP, CTX]] = -math.inf
        top = torch.topk(logits, top_k, dim=-1)
        picked = top.indices.gather(1, torch.multinomial(F.softmax(top.values, dim=-1), 1)).squeeze(1).tolist()
        for i in list(open_rows):
            if picked[i] == END:
                open_rows.discard(i)
            else:
                replies[i].append(vocab[picked[i]])
                rows[i].append(picked[i])
        if not open_rows:
            break
    # a reply that never reached <end> was cut off in the middle: not a real sentence
    return ["" if i in open_rows else detokenize(words) for i, words in enumerate(replies)]
