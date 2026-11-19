"""
train_reader.py - fine-tune Eidith's GPT into the READER (reader.py).

Starts from the trained GPT (config.GPT_FILE), adds a small layer that scores
intents, and trains on the SAME example sentences as train.py (plus their typo
and synonym versions). Half the time, a line Eidith could have said just
before is put in front, so the reader learns to use what she said, and also
to read a message alone.

    python tools/train_reader.py            # fair test: hide the same 20% as train.py,
                                            # compare classifier / reader / both
    python tools/train_reader.py --all      # then train on everything and install it

Needs PyTorch; much faster on a GPU (the laptop's Quadro: a few minutes).
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

import config
import train
from reader import IntentReader, encode


def context_pools(data):
    """For each intent: lines Eidith says that it often FOLLOWS (intents whose
    expect_next lists it), so the made-up 'before' lines are realistic."""
    replies = {i["tag"]: [r for r in i.get("replies", []) if "{" not in r] for i in data["intents"]}
    anything = [r for rs in replies.values() for r in rs]
    questions = [r for r in anything if r.endswith("?")]
    before = {}
    for intent in data["intents"]:
        for nxt in intent.get("expect_next", []):
            before.setdefault(nxt, []).extend(replies[intent["tag"]])
    for tag in ("yes", "no", "acknowledge", "tell_more"):
        before[tag] = before.get(tag, []) + questions          # answers follow questions
    return before, anything


def with_context(sentences, tags, pools, rng, chance=0.5):
    before, anything = pools
    out = []
    for s, t in zip(sentences, tags):
        b = None
        if rng.random() < chance:
            b = rng.choice(before[t]) if before.get(t) and rng.random() < 0.7 else rng.choice(anything)
        out.append((s, b))
    return out


def batches(items, size, rng):
    order = list(range(len(items)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [items[j] for j in order[i:i + size]]


def to_tensors(pairs, index, device):
    encoded = [encode(index, s, b) for s, b in pairs]
    length = max(map(len, encoded))
    tokens = torch.zeros(len(encoded), length, dtype=torch.long)
    for row, e in enumerate(encoded):
        tokens[row, :len(e)] = torch.tensor(e)
    last = torch.tensor([len(e) - 1 for e in encoded])
    return tokens.to(device), last.to(device)


@torch.no_grad()
def probabilities(model, pairs, index, device, size=256):
    model.eval()
    out = []
    for i in range(0, len(pairs), size):
        tokens, last = to_tensors(pairs[i:i + size], index, device)
        out.append(F.softmax(model(tokens, last), dim=-1).cpu().numpy())
    model.train()
    return np.concatenate(out)


def fine_tune(train_x, train_y, classes, data, args, dev=None):
    """Train the reader. dev = (sentences, tags) to pick the best epoch, or None."""
    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    saved = torch.load(config.GPT_FILE, map_location="cpu", weights_only=False)
    vocab, settings = saved["vocab"], dict(saved["settings"])
    index = {w: i for i, w in enumerate(vocab)}
    model = IntentReader(settings, len(classes))
    model.gpt.load_state_dict(saved["weights"])               # everything the GPT already learned
    model.to(device).train()
    print(f"Reader: {config.GPT_FILE.name} + intent layer, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"parameters, {len(classes)} intents, {len(train_x)} training sentences, on {device}")

    label = {c: i for i, c in enumerate(classes)}
    rng = random.Random(config.RANDOM_SEED)
    steps = args.epochs * ((len(train_x) + args.batch - 1) // args.batch)
    optimizer = torch.optim.AdamW([
        {"params": model.gpt.parameters(), "lr": args.lr},                 # small steps: keep what it knows
        {"params": model.intent_scores.parameters(), "lr": args.lr * 20},  # the new layer learns fast
    ], weight_decay=0.01)
    base = [g["lr"] for g in optimizer.param_groups]
    pools = context_pools(data)
    best, best_state, step, start = -1, None, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        items = list(zip(with_context(train_x, train_y, pools, rng), train_y))
        total = 0.0
        for batch in batches(items, args.batch, rng):
            tokens, last = to_tensors([p for p, _ in batch], index, device)
            target = torch.tensor([label[t] for _, t in batch], device=device)
            loss = F.cross_entropy(model(tokens, last), target, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            step += 1
            warm = min(1.0, step / 100)                                     # warm up, then straight down
            for g, lr in zip(optimizer.param_groups, base):
                g["lr"] = lr * warm * max(0.0, 1 - step / steps)
            optimizer.step()
            total += loss.item() * len(batch)
        line = f"  epoch {epoch}: loss {total / len(items):.3f}  ({(time.time() - start) / 60:.1f} min)"
        if dev:
            p = probabilities(model, [(s, None) for s in dev[0]], index, device)
            acc = float(np.mean([classes[i] == t for i, t in zip(p.argmax(1), dev[1])]))
            line += f"  dev accuracy {acc:.1%}"
            if acc > best:
                best, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(line, flush=True)
    if best_state:
        model.load_state_dict(best_state)
    model.cpu().eval()
    return model, vocab, settings, index


def save(model, vocab, settings, classes, path):
    torch.save({"vocab": vocab, "settings": settings, "classes": classes,
                "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "base_gpt": config.GPT_FILE.name}, path)
    print(f"Saved {path}")


def report(name, classes, probs, test_y):
    guesses = [classes[i] for i in probs.argmax(1)]
    strict = float(np.mean([g == t for g, t in zip(guesses, test_y)]))
    print(f"  {name:28} strict {strict:6.1%}   useful {train.useful_accuracy(test_y, guesses):6.1%}")
    return strict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="train on everything and install models/reader.pt")
    # measured 2026-11-19: dev accuracy 83.2% after 4 passes, 85.2% after 5, 84.8% after 6
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.manual_seed(config.RANDOM_SEED)

    data = train.load_intents()
    sentences, tags = train.get_examples(data)
    classes = sorted(set(tags))

    if args.all:
        all_x, all_y, _ = train.augment(sentences, tags)
        model, vocab, settings, _ = fine_tune(all_x, all_y, classes, data, args)
        save(model, vocab, settings, classes, config.READER_FILE)
        return

    # The same hidden 20% as train.py (same seed), so the comparison is fair
    train_x, test_x, train_y, test_y = train_test_split(
        sentences, tags, test_size=config.TEST_SIZE, stratify=tags, random_state=config.RANDOM_SEED)
    fit_x, dev_x, fit_y, dev_y = train_test_split(train_x, train_y, test_size=0.1, random_state=config.RANDOM_SEED)
    aug_x, aug_y, _ = train.augment(fit_x, fit_y)
    model, vocab, settings, index = fine_tune(aug_x, aug_y, classes, data, args, dev=(dev_x, dev_y))
    save(model, vocab, settings, classes, config.READER_FILE.with_name("reader_test.pt"))

    print(f"\nThe classifier (train.py's best settings), trained on the same 80%...")
    all_aug_x, all_aug_y, _ = train.augment(train_x, train_y)
    classifier = train.build_model(*train.load_best_settings()).fit(all_aug_x, all_aug_y)
    lr = classifier.predict_proba(test_x)
    lr = lr[:, [list(classifier.classes_).index(c) for c in classes]] if set(classifier.classes_) == set(classes) else None
    rd = probabilities(model, [(s, None) for s in test_x], index, "cpu")
    print(f"\nHidden test: {len(test_x)} sentences none of them saw")
    report("classifier", classes, lr, test_y)
    report("reader", classes, rd, test_y)
    for w in (0.3, 0.5, 0.7):
        report(f"both (reader weight {w})", classes, (1 - w) * lr + w * rd, test_y)
    np.savez(config.READER_FILE.with_name("reader_test_probs.npz"), lr=lr, rd=rd, classes=classes, y=test_y)


if __name__ == "__main__":
    main()
