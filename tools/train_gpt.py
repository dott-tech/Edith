"""
train_gpt.py - train Eidith's tiny GPT on your laptop (CPU).

    python tools/train_gpt.py                 # default: up to 75 minutes
    python tools/train_gpt.py --minutes 20    # shorter
    python tools/train_gpt.py --size medium   # ~6.3 million numbers, ~5 hours (overnight)
                                              # -> saved as models/tiny_gpt_medium.pt, so the
                                              #    small one stays in use until you compare them

Training text: ~300,000 real conversation turns (DailyDialog, PersonaChat,
EmpatheticDialogues; ALL of them, not only the robot-safe ones, because
here the model learns how language flows, and Eidith never says these
sentences directly) + Eidith's own sentences paired with her replies, so it
also learns her style.

How training works:
1. Words -> numbers, using the 6,000 most common words (others become <unk>).
2. The model reads a conversation turn and, at every position, guesses the
   next word. The "loss" measures how wrong the guesses were.
3. Backpropagation nudges all ~1.6 million numbers to make the guesses better.
4. Repeat for thousands of small batches. 2% of the data is held out to
   check the model on text it never trained on (the "validation loss").

Output: models/tiny_gpt.pt (the best version by validation loss).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import config
from build_replies import (pairs_dailydialog, pairs_empathetic, pairs_personachat, tidy, triples_blended_skill_talk,
                           triples_classic, triples_soda, triples_topical_chat, triples_wizard_of_wikipedia)
from gpt import CTX, END, MSG, PAD, REP, SPECIAL, UNK, Eidith_GPT, TinyGPT, tokenize

VOCAB_SIZE = 6000         # measured: 8,000 words made each step ~3x slower on a laptop CPU (--vocab to change)
MAX_LENGTH = 64           # tokens per example: <msg> message <rep> reply <end>
BATCH = 64
LEARNING_RATE = 1e-3
# Model sizes: (numbers per word, layers, attention heads, learning rate)
# Bigger models learn more slowly per step, so they get a smaller learning rate.
# "large" (~16M numbers + the word table) needs the graphics card: ~0.35 s per step on a Quadro P620
SIZES = {"small": (128, 4, 4, 1e-3), "medium": (256, 6, 8, 6e-4), "large": (384, 8, 8, 4e-4)}


def load_pairs():
    pairs = []
    for source in (pairs_dailydialog, pairs_personachat, pairs_empathetic):
        for message, reply, _ in source():
            pairs.append((tidy(message), tidy(reply)))
    # Eidith's own style: each training sentence paired with replies of its intent
    data = json.loads(config.INTENTS_FILE.read_text(encoding="utf-8"))
    rng = random.Random(config.RANDOM_SEED)
    own = 0
    for intent in data["intents"]:
        replies = [r for r in intent.get("replies", []) if "{" not in r]
        for pattern in intent["patterns"]:
            for reply in rng.sample(replies, min(2, len(replies))):
                pairs.append((pattern, reply))
                own += 1
    print(f"{len(pairs):,} pairs ({own:,} from Eidith's own intents)")
    return pairs


def load_triples(context_drop=0.0, own_repeat=1):
    """--context: (earlier line, message, reply) from ALL the conversation datasets,
    so the GPT learns what fits the whole exchange, not just the last message.
    context_drop: share of examples whose earlier line is left out, so the model
    also works when it only sees one message.
    own_repeat: Eidith's own sentences are used this many times, so her style
    isn't drowned out by a million other people's."""
    rng = random.Random(config.RANDOM_SEED)
    triples = []
    for source in (triples_classic, triples_topical_chat, triples_blended_skill_talk, triples_wizard_of_wikipedia):
        for before, message, reply, _ in source():
            triples.append((tidy(before) if before else "", tidy(message), tidy(reply)))
    soda = 0
    for before, message, reply, _ in triples_soda(every=config.GPT_SODA_EVERY):
        triples.append((tidy(before) if before else "", tidy(message), tidy(reply)))
        soda += 1
    if context_drop:
        triples = [("" if rng.random() < context_drop else b, m, r) for b, m, r in triples]
    own = [("", message, reply) for message, reply in own_style_pairs()] * own_repeat
    print(f"{len(triples) + len(own):,} examples ({soda:,} from SODA, {len(own):,} from Eidith's own intents"
          f"{f' = {own_repeat} copies' if own_repeat > 1 else ''})")
    return triples + own


def own_style_pairs():
    data = json.loads(config.INTENTS_FILE.read_text(encoding="utf-8"))
    rng = random.Random(config.RANDOM_SEED)
    for intent in data["intents"]:
        replies = [r for r in intent.get("replies", []) if "{" not in r]
        for pattern in intent["patterns"]:
            for reply in rng.sample(replies, min(2, len(replies))):
                yield pattern, reply


def build_vocab(pairs):
    counts = Counter()
    for row in pairs:
        for text in row:
            counts.update(tokenize(text))
    return SPECIAL + [w for w, _ in counts.most_common(VOCAB_SIZE - len(SPECIAL))]


def encode(pairs, vocab):
    index = {w: i for i, w in enumerate(vocab)}
    rows = []
    for row in pairs:
        before, message, reply = row if len(row) == 3 else ("", *row)
        m = [index.get(t, UNK) for t in tokenize(message)][-24:]
        if before:
            m = [index.get(t, UNK) for t in tokenize(before)][-12:] + [CTX] + m
        r = [index.get(t, UNK) for t in tokenize(reply)][:MAX_LENGTH - len(m) - 3]
        if not m or not r:
            continue
        row = [MSG] + m + [REP] + r + [END]
        rows.append(row + [PAD] * (MAX_LENGTH - len(row)))
    return torch.tensor(rows, dtype=torch.int32)


def batches_by_length(data):
    """Group examples of similar length, so a batch isn't mostly <pad>.
    Each batch is cut to its longest real example: ~2-3x faster training."""
    lengths = (data != PAD).sum(dim=1)
    order = torch.argsort(lengths.float() + torch.rand(len(data)) * 3)   # similar lengths together, a bit shuffled
    batches = [order[i:i + BATCH] for i in range(0, len(order) - BATCH, BATCH)]
    random.shuffle(batches)
    return batches


def loss_on(model, batch):
    longest = int((batch != PAD).sum(dim=1).max())
    batch = batch[:, :longest].long()
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), ignore_index=PAD)


def main():
    global MAX_LENGTH, VOCAB_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=75)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--out", default=None, help="where to save (default: depends on --size)")
    parser.add_argument("--context", action="store_true", help="train on 'earlier line <ctx> message -> reply'")
    parser.add_argument("--context-drop", type=float, default=0.0,
                        help="--context: share of examples trained WITHOUT the earlier line (e.g. 0.5)")
    parser.add_argument("--own-repeat", type=int, default=1, help="--context: copies of Eidith's own sentences")
    parser.add_argument("--vocab", type=int, default=VOCAB_SIZE, help="words the model knows (more = fewer <unk>)")
    parser.add_argument("--device", default="auto", help="auto (graphics card if PyTorch sees one), cuda or cpu")
    args = parser.parse_args()
    size, layers, heads, top_rate = SIZES[args.size]
    out = Path(args.out) if args.out else (config.GPT_FILE if args.size == "small"
                                           else config.GPT_FILE.with_name(f"tiny_gpt_{args.size}.pt"))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Training on: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")
    torch.manual_seed(config.RANDOM_SEED)
    torch.set_num_threads(os.cpu_count() // 2 or 1)     # real cores only


    VOCAB_SIZE = args.vocab
    if args.context:
        MAX_LENGTH = 80                   # room for the earlier line too
    pairs = load_triples(args.context_drop, args.own_repeat) if args.context else load_pairs()
    vocab = build_vocab(pairs)
    data = encode(pairs, vocab)
    data = data[torch.randperm(len(data))]
    split = int(len(data) * 0.98)
    train, valid = data[:split], data[split:split + 4000]
    print(f"{len(train):,} training examples, {len(valid):,} for validation")

    unknown = (data == UNK).sum().item() / max(1, ((data != PAD) & (data > END)).sum().item())
    print(f"Vocabulary: {len(vocab):,} words ({unknown:.1%} of words in the data are <unk>)")

    model = TinyGPT(len(vocab), size=size, layers=layers, heads=heads, max_length=MAX_LENGTH).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=top_rate, weight_decay=0.1)
    total_steps = args.epochs * (len(train) // BATCH)
    warmup = 300
    planned = False         # after 200 steps: shrink total_steps if --minutes ends training first

    def learning_rate(step):          # warm up, then slowly lower the learning rate (cosine)
        if step < warmup:
            return top_rate * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return top_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    def validate():
        model.eval()
        with torch.no_grad():
            losses = [loss_on(model, valid[i:i + 256].to(device)).item() for i in range(0, len(valid), 256)]
        model.train()
        return sum(losses) / len(losses)

    start, step, best = time.time(), 0, float("inf")
    print(f"Training for up to {args.epochs} epochs / {args.minutes:.0f} minutes...")
    done = False
    for epoch in range(args.epochs):
        for indices in batches_by_length(train):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            loss = loss_on(model, train[indices].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step in (200, 3000):
                # The learning rate should finish lowering when training ends. If the
                # time limit comes before the last epoch, plan for the time limit instead.
                # Planned twice: a graphics card slows down a bit once it's warm (measured:
                # 0.42 -> 0.52 s per step in the first 15 minutes).
                if not planned:
                    planned = total_steps          # what the epochs alone would need
                fits = int(0.95 * args.minutes * 60 / ((time.time() - start) / step))   # 5%: validation pauses
                if fits < planned:
                    print(f"  ({args.minutes:.0f} minutes fit ~{fits:,} of {planned:,} steps: "
                          f"~{fits / (len(train) // BATCH):.1f} epochs, schedule adjusted)", flush=True)
                    total_steps = fits
            if step % 500 == 0:
                minutes = (time.time() - start) / 60
                valid_loss = validate()
                print(f"  epoch {epoch + 1} step {step:,}  train loss {loss.item():.2f}  "
                      f"valid loss {valid_loss:.2f}  ({minutes:.1f} min)", flush=True)
                if valid_loss < best:     # keep the best version, saved safely
                    best = valid_loss
                    temp = out.with_suffix(".tmp")
                    weights = {name: w.detach().cpu() for name, w in model.state_dict().items()}   # loads on any computer
                    torch.save({"vocab": vocab, "settings": model.settings, "weights": weights,
                                "valid_loss": best, "context": args.context}, temp)
                    os.replace(temp, out)
                if minutes > args.minutes:
                    done = True
                    break
        if done:
            break
    print(f"Best validation loss: {best:.2f} (perplexity {math.exp(best):.0f}) after {(time.time() - start) / 60:.0f} min")

    gpt = Eidith_GPT(out)
    print("\nSample replies it writes:")
    for message in ["hi, how are you?", "i lost my wallet", "i got a new puppy!", "my exam was hard", "what do you do for fun?"]:
        print(f"  {message!r} -> {gpt.write(message)!r}")


if __name__ == "__main__":
    main()
