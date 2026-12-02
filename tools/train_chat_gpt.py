"""
train_chat_gpt.py - fine-tune Edith's GPT to read the WHOLE chat (chat_gpt.py).

    python tools/train_chat_gpt.py                  # writer, then picker, then the test
    python tools/train_chat_gpt.py --only test      # just the test (or: writer, picker)
    python tools/train_chat_gpt.py --more           # train MORE, starting from the finished models.
                                                    # Saved as ..._v2.pt, only if better: the first
                                                    # models are never changed

It starts from her own GPT (config.GPT_FILE) and never changes that file. It saves
two new ones: models/chat_gpt_writer.pt and models/chat_gpt_picker.pt.

Data: the three conversation datasets already in data/external (DailyDialog,
PersonaChat, EmpatheticDialogues), as WHOLE conversations, plus Edith's own lines.

- The model READS every turn, but only LEARNS TO WRITE replies that pass
  creative_safe (replies.py): a robot must not learn to say "my wife".
- Conversations are split 94% / 3% / 3% (train / valid / test) by their first
  line, so two copies of the same conversation are always on the same side.
  "valid" chooses the best version, "test" is only used for the final numbers.

Honest limit: her GPT was already trained on message/reply pairs from these
same datasets, so it may have seen pairs from the test chats back then. The
test compares the old and new models fairly with each other only in part
(both start from that GPT). Only new, hand-written chats are truly unseen.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(errors="replace")
import torch
import torch.nn.functional as F

import config
from build_replies import EXT, tidy
from chat_gpt import (MAX_LENGTH, MAX_REPLY, PICKER_FILE, WRITER_FILE, ChatModel, chat_tokens, pad_rows,
                      turn_tokens, write_batch)
from gpt import PAD, Eidith_GPT
from replies import creative_safe
from train_gpt import own_style_pairs

WRITER_V2, PICKER_V2 = (p.with_name(p.stem + "_v2.pt") for p in (WRITER_FILE, PICKER_FILE))
MORE_WRITER_RATE, MORE_PICKER_RATE = 1e-4, 3e-5      # --more: smaller steps, they already know a lot
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IGNORE = -100                # a word the model reads but isn't trained to write
BATCH_TOKENS = 12_000        # words per batch (short chats: more of them)
WRITER_RATE, PICKER_RATE = 2e-4, 5e-5
WRONG = 6                    # wrong replies per real one when training the picker


# ---------- Conversations ----------

def conversations():
    for dialog in json.loads(zipfile.ZipFile(EXT / "dailydialog" / "data.zip").read("data/dialogues.json")):
        yield [t["utterance"] for t in dialog["turns"]]
    for name in ("train_none_original.txt", "valid_none_original.txt"):
        chat = []
        for line in (EXT / "personachat" / name).read_text(encoding="utf-8").splitlines():
            number, _, rest = line.partition(" ")
            if number == "1" and chat:
                yield chat
                chat = []
            parts = rest.split("\t")
            if len(parts) >= 2:
                chat += parts[:2]
        if chat:
            yield chat
    chats = defaultdict(list)
    for name in ("train.csv", "valid.csv", "test.csv"):
        with open(EXT / "empatheticdialogues" / name, encoding="utf-8", newline="") as f:
            rows = csv.reader(f)
            next(rows)
            for row in rows:
                if len(row) >= 6:
                    chats[row[0]].append((int(row[1]), row[5]))
    for chat in chats.values():
        yield [text for _, text in sorted(chat)]


def bucket(chat):
    """0-99 from the first line: copies of a chat always land on the same side of the split."""
    return int(hashlib.md5(chat[0].lower().encode()).hexdigest(), 16) % 100


def saved_pieces():
    """Pieces of the four datasets that aren't on this laptop (Topical-Chat, Blended Skill Talk,
    Wizard of Wikipedia, SODA). tools/build_replies.py kept 404,740 of their exchanges for her
    learned replies, as (line before, message, reply). When one exchange clearly continues another,
    they're joined again. Most pieces are still only 3 turns: more topics, NOT long conversations."""
    import pickle
    with open(config.LEARNED_REPLIES_FILE, "rb") as f:            # our own file, made by build_replies.py
        data = pickle.load(f)
    triples = [(b, m, r) for b, m, r in zip(data.get("befores") or [], data["messages"], data["replies"]) if b]
    starts = defaultdict(list)
    for i, (before, message, _) in enumerate(triples):
        starts[before, message].append(i)
    follow, has_previous = {}, set()
    for i, (_, message, reply) in enumerate(triples):
        found = starts.get((message, reply.lower()), [])
        if len(found) == 1 and found[0] != i and found[0] not in has_previous:      # only if there's no doubt
            follow[i] = found[0]
            has_previous.add(found[0])
    for i, triple in enumerate(triples):
        if i in has_previous:
            continue
        chat, at, seen = [tidy(t) for t in triple], i, {i}
        while follow.get(at) is not None and follow[at] not in seen:
            at = follow[at]
            seen.add(at)
            chat.append(tidy(triples[at][2]))
        yield chat


DOWNLOADS = config.BIG_DATA_DIR / "downloads"
WIZARD = DOWNLOADS / "wizard_of_wikipedia_archive" / "wizard_of_wikipedia.tgz"


def one_turn_each(turns):
    """[(who, text), ...] -> texts where the two people really take turns (two messages in a row
    by the same person become one). None if more than two people talk: we'd mix up who is who."""
    out, last, people = [], None, set()
    for who, text in turns:
        people.add(who)
        if who == last:
            out[-1] += " " + text
        else:
            out.append(text)
        last = who
    return out if len(people) <= 2 else None


def more_conversations():
    """(dataset, chat): WHOLE conversations from the four bigger datasets her GPT was trained on.
    Topical-Chat is the important one: about 22 turns on a topic (the first three: 4 to 15)."""
    import pyarrow.parquet as pq
    for path in sorted((DOWNLOADS / "topical_chat").glob("*.json")):
        for chat in json.loads(path.read_text(encoding="utf-8")).values():
            yield "topical", one_turn_each([(t["agent"], t["message"]) for t in chat["content"]])
    for path in sorted((DOWNLOADS / "blended_skill_talk").glob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            turns = list(row["previous_utterance"])
            for free, guided in zip(row["free_messages"], row["guided_messages"]):
                turns += [free, guided]
            yield "blended", turns
    if WIZARD.exists():              # read from inside the archive: nothing is unpacked to the disk
        import tarfile
        with tarfile.open(WIZARD, "r:gz") as archive:
            member = next((m for m in archive if m.isfile() and Path(m.name).name == "data.json"), None)
            chats = json.load(archive.extractfile(member)) if member else []
        for chat in chats:
            yield "wizard", one_turn_each([(t["speaker"].split("_")[0], t["text"]) for t in chat["dialog"]])
    number = 0
    soda = DOWNLOADS / "soda" / "train.parquet"
    if soda.exists():                # every 16th, like her current GPT (these were written by an AI)
        for batch in pq.ParquetFile(soda).iter_batches(batch_size=5000, columns=["dialogue", "speakers"]):
            for row in batch.to_pylist():
                number += 1
                if number % config.GPT_SODA_EVERY == 0 and len(row["dialogue"]) == len(row["speakers"]):
                    yield "soda", one_turn_each(list(zip(row["speakers"], row["dialogue"])))


def load(pieces=False, full=False):
    """{"train": [...], "valid": [...], "test": [...]}, each chat a list of turns."""
    parts, dropped = defaultdict(list), 0
    for chat in conversations():
        chat = [tidy(t) for t in chat if t.strip()]
        if len(chat) < 2 or any(len(t) > 1500 for t in chat):     # a broken row (one was 32,000 words)
            dropped += 1
            continue
        number = bucket(chat)
        parts["test" if number < 3 else "valid" if number < 6 else "train"].append(chat)
    if full:
        # The first three datasets keep exactly their old valid and test chats. Long Topical-Chat chats
        # are held out too ("long_valid", "long_test"): that's what really tests a long conversation.
        counts, skipped = defaultdict(int), 0
        held_out = {chat[0].lower() for part in ("valid", "test") for chat in parts[part]}
        for name, chat in more_conversations():
            chat = [tidy(t) for t in chat or [] if t and t.strip()]
            if len(chat) < 2 or any(len(t) > 1500 for t in chat):
                skipped += 1
                continue
            number = bucket(chat)
            if number < 6 or chat[0].lower() in held_out:
                if name == "topical" and len(chat) >= 16:
                    parts["long_test" if number < 3 else "long_valid"].append(chat)
                    counts["topical, held out"] += 1
                else:
                    skipped += 1                        # (never trained on: it starts like a held-out chat)
                continue
            parts["train"].append(chat)
            counts[name] += 1
        print("Added: " + ", ".join(f"{n:,} {name}" for name, n in counts.items()) + f" ({skipped:,} left out)", flush=True)
    if pieces:          # only for training: "valid" and "test" stay the same WHOLE chats as before
        held_out = {" ".join(chat[:2]).lower() for part in ("valid", "test") for chat in parts[part]}
        extra = [c for c in saved_pieces() if bucket(c) >= 6 and " ".join(c[:2]).lower() not in held_out]
        parts["train"] += extra
        print(f"{len(extra):,} pieces of other datasets added to the training chats", flush=True)
    print("Conversations: " + ", ".join(f"{len(parts[p]):,} {p}" for p in ("train", "valid", "test", "long_valid", "long_test") if p in parts)
          + f" ({dropped} broken or too short)", flush=True)
    return parts


def moments(chats, min_before=1):
    """Every place where a safe reply was given: (turns before it, the reply).
    The person who replies is Edith, the other one is you."""
    out = []
    for chat in chats:
        for i in range(min_before, len(chat)):
            if creative_safe(chat[i]):
                out.append(([(t, (i - j) % 2 == 0) for j, t in enumerate(chat[:i])], chat[i]))
    return out


# ---------- The writer ----------

def writer_row(index, turns):
    """(numbers, labels): labels only where a safe reply of Edith's is being written."""
    tokens, labels = [], []
    for number, (text, hers) in enumerate(turns):
        turn = turn_tokens(index, text, hers)
        if len(tokens) + len(turn) > MAX_LENGTH:
            break
        learn = hers and number > 0 and creative_safe(text)
        tokens += turn
        labels += [IGNORE] + (turn[1:] if learn else [IGNORE] * (len(turn) - 1))
    return (tokens, labels) if any(x != IGNORE for x in labels) else None


def writer_rows(index, chats, own=False):
    rows = []
    for chat in chats:
        sizes = [len(turn_tokens(index, t, True)) for t in chat]
        for side in (0, 1):                     # each person gets to be Edith once
            turns = [(t, i % 2 == side) for i, t in enumerate(chat)]
            rows.append(writer_row(index, turns))
            if sum(sizes) > MAX_LENGTH:         # too long for one row: the END too, where memory matters most
                start, room = len(chat), MAX_LENGTH
                while start > 0 and sizes[start - 1] <= room:
                    start -= 1
                    room -= sizes[start]
                if 0 < start < len(chat) - 1:
                    rows.append(writer_row(index, turns[start:]))
    if own:
        rows += [writer_row(index, [(m, False), (r, True)]) for m, r in own_style_pairs()]
    return [r for r in rows if r]


def batches(rows, length, shuffle=True):
    order = sorted(range(len(rows)), key=lambda i: length(rows[i]) + (random.random() * 8 if shuffle else 0))
    out, batch, widest = [], [], 0
    for i in order:
        size = length(rows[i])
        if batch and max(widest, size) * (len(batch) + 1) > BATCH_TOKENS:
            out.append(batch)
            batch, widest = [], 0
        batch.append(rows[i])
        widest = max(widest, size)
    if batch:
        out.append(batch)
    if shuffle:
        random.shuffle(out)
    return out


def writer_loss(model, batch, move=False):
    tokens = pad_rows([t for t, _ in batch], DEVICE)
    labels = torch.full_like(tokens, IGNORE)
    for i, (_, row) in enumerate(batch):
        labels[i, :len(row)] = torch.tensor(row, device=DEVICE)
    offset = None
    if move:                                    # half of the rows start later (see ChatModel.features)
        room = MAX_LENGTH - tokens.shape[1]
        offset = (torch.rand(len(batch), device=DEVICE) * (room + 1)).long()
        offset *= (torch.rand(len(batch), device=DEVICE) < 0.5)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        logits = model.head(model.features(tokens[:, :-1], offset))
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                           ignore_index=IGNORE, reduction="sum"), int((labels[:, 1:] != IGNORE).sum())


def bigger_gpt():
    """Her GPT, with room for 512 words instead of 80. Everything it learned is kept;
    the new positions start as copies of the later old ones, and training adjusts them."""
    saved = torch.load(config.GPT_FILE, map_location="cpu", weights_only=False)
    settings = dict(saved["settings"], max_length=MAX_LENGTH)
    weights = dict(saved["weights"])
    old = weights["positions.weight"]
    new = torch.empty(MAX_LENGTH, old.shape[1])
    new[:len(old)] = old
    half = len(old) // 2
    for i in range(len(old), MAX_LENGTH):
        new[i] = old[half + (i - half) % (len(old) - half)]
    weights["positions.weight"] = new
    model = ChatModel(**settings)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if set(missing) != {"score.weight", "score.bias"} or unexpected:
        raise SystemExit(f"{config.GPT_FILE.name} doesn't fit chat_gpt.py: {missing} {unexpected}")
    return model.to(DEVICE), saved["vocab"]


def save(model, vocab, path, **numbers):
    temp = path.with_suffix(".tmp")
    torch.save({"vocab": vocab, "settings": model.settings, **numbers,
                "weights": {n: w.detach().cpu().clone() for n, w in model.state_dict().items()}}, temp)
    os.replace(temp, path)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = ChatModel(**saved["settings"])
    model.load_state_dict(saved["weights"])
    return model.to(DEVICE).eval(), saved["vocab"]


def train_loop(model, epochs, rate, make_batches, step_loss, validate, on_best):
    """The same training steps for both models: warm up, cosine learning rate, keep the best."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.05)
    start, step, best, total = time.time(), 0, validate(), None
    print(f"  before training: valid {best:.3f}", flush=True)
    for epoch in range(epochs):
        todo = make_batches()
        total = total or epochs * len(todo)
        model.train()
        for batch in todo:
            progress = min(1.0, step / total)
            for group in optimizer.param_groups:
                group["lr"] = rate * min(1.0, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
            loss = step_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
        value = validate()
        print(f"  epoch {epoch + 1}/{epochs}: valid {value:.3f}{'  (best, saved)' if value < best else ''}"
              f"  ({(time.time() - start) / 60:.1f} min)", flush=True)
        if value < best:
            best = value
            on_best(value)
        elif epoch >= 1:
            print("  (no better: stopping)")
            break


def train_writer(parts, epochs, more=False):
    print("\nWRITER: learns to write the next reply from the whole chat" + (" (more training)" if more else ""), flush=True)
    model, vocab = load_model(WRITER_FILE) if more else bigger_gpt()
    out = WRITER_V2 if more else WRITER_FILE
    index = {w: i for i, w in enumerate(vocab)}
    train = writer_rows(index, parts["train"], own=True)
    valid = writer_rows(index, parts["valid"] + parts.get("long_valid", []))
    print(f"  {len(train):,} training rows, {sum(len(t) for t, _ in train) / 1e6:.1f} million words", flush=True)

    def step_loss(batch):
        total, count = writer_loss(model, batch, move=True)
        return total / max(1, count)

    @torch.no_grad()
    def validate():
        model.eval()
        sums = [writer_loss(model, b) for b in batches(valid, lambda r: len(r[0]), shuffle=False)]
        return sum(s.item() for s, _ in sums) / sum(c for _, c in sums)

    train_loop(model, epochs, MORE_WRITER_RATE if more else WRITER_RATE,
               lambda: batches(train, lambda r: len(r[0])), step_loss, validate,
               lambda value: save(model, vocab, out, valid_loss=value))
    if more and not out.exists():
        print("  no better than the first writer: the first one stays", flush=True)


# ---------- The picker ----------

def context_of(index, turns):
    return chat_tokens(index, turns, MAX_LENGTH - MAX_REPLY - 2)


def with_wrong(index, chosen, pool, made_up, rng, count):
    """Rows for the picker: the real reply FIRST, then `count` wrong ones."""
    rows = []
    for number, (turns, reply) in enumerate(chosen):
        wrong = [made_up[number]] if made_up and made_up[number] and made_up[number].lower() != reply.lower() else []
        earlier = [t for t, hers in turns if hers and t.lower() != reply.lower()]
        if earlier:
            wrong.append(rng.choice(earlier))          # she already said this one
        while len(wrong) < count:
            other = rng.choice(pool)
            if other.lower() != reply.lower():
                wrong.append(other)
        context = context_of(index, turns)
        rows.append([context + turn_tokens(index, r, True)[:MAX_REPLY + 2] for r in [reply] + wrong])
    return rows


def picker_scores(model, group):
    rows = [row for options in group for row in options]
    last = torch.tensor([len(r) - 1 for r in rows], device=DEVICE)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        scores = model.scores(pad_rows(rows, DEVICE), last)
    return scores.float().view(len(group), -1)


@torch.no_grad()
def make_up(writer, vocab, index, chosen):
    """One reply by the writer for each moment (similar lengths together: faster)."""
    out = [""] * len(chosen)
    contexts = [context_of(index, turns) + [3] for turns, _ in chosen]           # 3 = <rep>
    order = sorted(range(len(chosen)), key=lambda i: len(contexts[i]))
    for start in range(0, len(order), 64):
        ids = order[start:start + 64]
        for i, text in zip(ids, write_batch(writer, vocab, [contexts[i] for i in ids])):
            out[i] = text
    return out


def newest(first, second):
    return second if second.exists() else first


def train_picker(parts, epochs, examples, more=False):
    print("\nPICKER: learns to choose the real reply among wrong ones" + (" (more training)" if more else ""), flush=True)
    out = PICKER_V2 if more else PICKER_FILE
    writer_file = newest(WRITER_FILE, WRITER_V2) if more else WRITER_FILE
    print(f"  wrong replies written by {writer_file.name}", flush=True)
    writer, vocab = load_model(writer_file)
    index = {w: i for i, w in enumerate(vocab)}
    rng = random.Random(config.RANDOM_SEED)
    train_all, valid_all = moments(parts["train"]), moments(parts["valid"])
    long_valid = moments(parts.get("long_valid", []), min_before=8)
    pool, valid_pool = [r for _, r in train_all], [r for _, r in valid_all + long_valid]
    train = rng.sample(train_all, min(examples, len(train_all)))
    valid = rng.sample(valid_all, min(1500, len(valid_all))) + rng.sample(long_valid, min(1000, len(long_valid)))
    start = time.time()
    made_train, made_valid = make_up(writer, vocab, index, train), make_up(writer, vocab, index, valid)
    print(f"  {len(train):,} moments, each with a reply the writer made up ({(time.time() - start) / 60:.1f} min)", flush=True)
    valid_rows = with_wrong(index, valid, valid_pool, made_valid, rng, WRONG)
    # starts from the writer (it already reads whole chats), or with --more from the finished picker:
    # its score "before training" is the first picker's, on exactly the same choices
    model, _ = load_model(PICKER_FILE if more else WRITER_FILE)
    if more:
        del writer
        torch.cuda.empty_cache()

    def length(options):
        return max(len(o) for o in options) * len(options)

    def step_loss(group):
        scores = picker_scores(model, group)
        return F.cross_entropy(scores, torch.zeros(len(group), dtype=torch.long, device=DEVICE))

    @torch.no_grad()
    def validate():
        model.eval()
        total = sum(step_loss(g).item() * len(g) for g in batches(valid_rows, length, shuffle=False))
        return total / len(valid_rows)

    train_loop(model, epochs, MORE_PICKER_RATE if more else PICKER_RATE,
               lambda: batches(with_wrong(index, train, pool, made_train, rng, WRONG), length),
               step_loss, validate, lambda value: save(model, vocab, out, valid_loss=value))
    if more and not out.exists():
        print("  no better than the first picker: the first one stays", flush=True)


# ---------- The test ----------

@torch.no_grad()
def reply_loss(model, index, chosen, keep=None):
    """How surprised is the writer by the real replies? (lower = better) keep: only the last N turns."""
    rows = []
    for turns, reply in chosen:
        context = context_of(index, turns[-keep:] if keep else turns)
        answer = turn_tokens(index, reply, True)[:MAX_REPLY + 2]
        rows.append((context + answer, [IGNORE] * (len(context) + 1) + answer[1:]))
    sums = [writer_loss(model, b) for b in batches(rows, lambda r: len(r[0]), shuffle=False)]
    return sum(s.item() for s, _ in sums) / sum(c for _, c in sums)


def test(parts, more=False):
    files = [newest(WRITER_FILE, WRITER_V2), newest(PICKER_FILE, PICKER_V2)] if more else [WRITER_FILE, PICKER_FILE]
    print(f"\nTEST (chats kept out of this fine-tuning), with {files[0].name} and {files[1].name}", flush=True)
    writer, vocab = load_model(files[0])
    picker, _ = load_model(files[1])
    index = {w: i for i, w in enumerate(vocab)}
    old = Eidith_GPT()
    rng = random.Random(1)
    everything = moments(parts["test"])
    pool = [r for _, r in everything]
    groups = {"any point in a chat": everything,
              "late in a chat (8+ turns before)": [m for m in everything if len(m[0]) >= 8]}
    if parts.get("long_test"):
        groups["LONG Topical-Chat chats (14+ turns before)"] = moments(parts["long_test"], min_before=14)
    for name, all_moments in groups.items():
        chosen = rng.sample(all_moments, min(1000, len(all_moments)))
        print(f"\n{name}: {len(chosen)} moments")
        # 1. Does reading more of the chat help the writer?
        print(f"  writer's loss on the real reply (lower = better): whole chat {reply_loss(writer, index, chosen):.3f}, "
              f"last 2 turns only {reply_loss(writer, index, chosen, keep=2):.3f}, "
              f"last message only {reply_loss(writer, index, chosen, keep=1):.3f}")
        # 2. The real reply among 10 (9 wrong, from other chats and earlier in the same chat)
        right = {"old GPT's judge": 0, "new picker, whole chat": 0, "new picker, last message only": 0}
        made = make_up(writer, vocab, index, chosen)
        beats = 0
        for number, (turns, reply) in enumerate(chosen):
            wrong = []
            earlier = [t for t, hers in turns if hers and t.lower() != reply.lower()]
            if earlier:
                wrong.append(rng.choice(earlier))
            while len(wrong) < 9:
                other = rng.choice(pool)
                if other.lower() != reply.lower():
                    wrong.append(other)
            options = [reply] + wrong
            fits = old.judge_many(turns[-1][0], options)
            right["old GPT's judge"] += max(range(10), key=lambda i: fits[i]) == 0
            for label, seen in (("new picker, whole chat", turns), ("new picker, last message only", turns[-1:])):
                context = context_of(index, seen)
                rows = [[context + turn_tokens(index, o, True)[:MAX_REPLY + 2] for o in options]]
                with torch.no_grad():
                    right[label] += int(picker_scores(picker, rows)[0].argmax()) == 0
            # 3. The real reply against one the writer made up
            context = context_of(index, turns)
            pair = [[context + turn_tokens(index, o, True)[:MAX_REPLY + 2] for o in (reply, made[number] or "hmm .")]]
            with torch.no_grad():
                beats += int(picker_scores(picker, pair)[0].argmax()) == 0
        for label, count in right.items():
            print(f"  picks the real reply out of 10 (chance: 10%): {label} {count / len(chosen):.1%}")
        print(f"  picks the real reply over the writer's made-up one (chance: 50%): {beats / len(chosen):.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("writer", "picker", "test"))
    parser.add_argument("--writer-epochs", type=int, default=6)
    parser.add_argument("--picker-epochs", type=int, default=3)
    parser.add_argument("--examples", type=int, default=40_000, help="moments the picker trains on (per epoch)")
    parser.add_argument("--more", action="store_true", help="train more, from the finished models (saved as v2)")
    parser.add_argument("--pieces", action="store_true",
                        help="also train on the pieces of the other datasets saved in her learned replies")
    parser.add_argument("--full", action="store_true",
                        help="also train on whole chats from the four datasets in config.BIG_DATA_DIR/downloads")
    parser.add_argument("--first-models", action="store_true", help="test: the first models, even if there are v2 ones")
    parser.add_argument("--small", type=int, default=0, help="use only this many training chats (a quick check)")
    args = parser.parse_args()
    random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)
    print(f"Training on: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}, from {config.GPT_FILE.name}")
    if args.more and args.only != "test":
        old = [p.name for p in (WRITER_V2, PICKER_V2) if p.exists()]
        if old:
            raise SystemExit(f"{old} already there: move them away first, so nothing gets mixed up")
    parts = load(args.pieces, args.full)
    if args.small:
        parts["train"] = parts["train"][::max(1, len(parts["train"]) // args.small)]
    if args.only in (None, "writer"):
        train_writer(parts, args.writer_epochs, args.more)
    if args.only in (None, "picker"):
        train_picker(parts, args.picker_epochs, args.examples, args.more)
    if args.only in (None, "test"):
        test(parts, args.more and not args.first_models)


if __name__ == "__main__":
    main()
