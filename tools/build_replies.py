"""
build_replies.py - build Eidith's "learned replies" from real human conversations.

    python tools/build_replies.py

Idea: in ~300,000 real conversation turns, when someone said X, what did the
other person answer? When Eidith hears something she has no intent for
("i went to the market today"), she finds the most similar message people
actually said, and uses the reply a human gave to it ("That sounds fun! What
did you buy?"). This is a "retrieval-based" chatbot: the replies are real
human sentences, so they're grammatical, and Eidith picks them herself.

THE FILTER (the most important part): real people say things like "my mom
is a nurse" or "I have three kids". If Eidith said those, she'd be lying
about having a life. So only replies that make NO claims about the speaker
are kept: no "my", "I have", "I work", "we"... except a short list of
things a robot can honestly say ("I'm sorry", "I hope", "I think", "I'm
glad"). What's left is mostly reactions and questions about YOU.

Datasets (download with tools/download_datasets.py):
- DailyDialog (CC BY-NC-SA 4.0), PersonaChat (CC BY 4.0),
  EmpatheticDialogues (CC BY-NC 4.0)

Output: models/learned_replies.joblib
"""
import csv
import json
import pickle
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from features import MeaningVectors
from replies import robot_safe      # the filter lives in replies.py: creative mode uses it too

EXT = config.EXTERNAL_DIR


def tidy(text):
    """PersonaChat is written 'hi , how are you ?' -> 'Hi, how are you?'"""
    text = text.replace("_comma_", ",").strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s+'\s*", "'", text)             # "don ' t" -> "don't"
    text = re.sub(r"\s+n't", "n't", text)
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1].upper() + text[1:]


def pairs_dailydialog():
    dialogs = json.loads(zipfile.ZipFile(EXT / "dailydialog" / "data.zip").read("data/dialogues.json"))
    for dialog in dialogs:
        turns = [t["utterance"] for t in dialog["turns"]]
        for message, reply in zip(turns, turns[1:]):
            yield message, reply, "dailydialog"


def pairs_personachat():
    for name in ("train_none_original.txt", "valid_none_original.txt"):
        previous = None
        for line in (EXT / "personachat" / name).read_text(encoding="utf-8").splitlines():
            number, _, rest = line.partition(" ")
            parts = rest.split("\t")
            if len(parts) < 2:
                continue
            message, reply = parts[0], parts[1]
            if number == "1":
                previous = None
            if previous:                       # the bot's last line -> the person's next line
                yield previous, message, "personachat"
            yield message, reply, "personachat"
            previous = reply


def pairs_empathetic():
    rows = []
    for name in ("train.csv", "valid.csv", "test.csv"):
        with open(EXT / "empatheticdialogues" / name, encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if len(row) >= 6:
                    rows.append((row[0], int(row[1]), row[5]))
    rows.sort()
    for (conv_a, _, message), (conv_b, _, reply) in zip(rows, rows[1:]):
        if conv_a == conv_b:
            yield message, reply, "empathetic"


def main():
    start = time.time()
    messages, replies, sources, seen = [], [], [], set()
    total = 0
    for source in (pairs_dailydialog, pairs_personachat, pairs_empathetic):
        for message, reply, name in source():
            total += 1
            message, reply = tidy(message), tidy(reply)
            if not 2 <= len(message.split()) <= 30 or not robot_safe(reply):
                continue
            key = (message.lower(), reply.lower())
            if key in seen:
                continue
            seen.add(key)
            messages.append(message.lower())
            replies.append(reply)
            sources.append(name)
    print(f"Kept {len(replies):,} of {total:,} conversation pairs ({len(replies) / total:.0%}) after the robot-safe filter")
    for name in ("dailydialog", "personachat", "empathetic"):
        print(f"  {name}: {sources.count(name):,}")

    # Two ways to compare messages: shared words (TF-IDF) and meaning (FastText vectors)
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                                 sublinear_tf=True, min_df=2, dtype=np.float32)
    matrix = vectorizer.fit_transform(messages)
    meanings = MeaningVectors().transform(messages).toarray().astype(np.float16)   # 105k x 100, half size

    config.MODELS_DIR.mkdir(exist_ok=True)
    with open(config.LEARNED_REPLIES_FILE, "wb") as f:     # plain pickle: no extra loading overhead
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "replies": replies, "messages": messages}, f)
    np.save(config.LEARNED_REPLIES_FILE.with_suffix(".meanings.npy"), meanings)
    size = sum(p.stat().st_size for p in config.MODELS_DIR.glob("learned_replies*")) / 1e6
    print(f"Saved to {config.LEARNED_REPLIES_FILE} (+ meanings, {size:.0f} MB) in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
