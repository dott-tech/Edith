"""
build_full_wikipedia.py - the FULL English Wikipedia for Edith's encyclopedia.

    python tools/build_full_wikipedia.py

Simple English Wikipedia (tools/build_encyclopedia.py) has 241,000 articles.
The full English Wikipedia has ~6.4 million (5.9 million are kept: no lists or tiny pages). Edith checks Simple Wikipedia
first (easier English, good for speaking) and uses this one when Simple
Wikipedia doesn't know the subject.

The download is big (41 files, 11.6 GB), so it's STREAMED: one file is
downloaded, the first paragraphs of each article are kept, the file is
deleted, then the next one. Never more than ~0.5 GB of temporary space.
If it stops (internet, laptop sleep...), run it again: it continues where
it left off.

Output: config.FULL_WIKIPEDIA_FILE (outside OneDrive, 2.9 GB), same layout as
models/encyclopedia.db, so encyclopedia.py reads both the same way.

Data: Wikipedia (1 November 2023 dump), cleaned plain text by the Wikimedia
Foundation on Hugging Face. CC BY-SA 3.0 / GFDL.
"""
import re
import socket
import sqlite3
import sys
import time
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from build_encyclopedia import DISAMBIGUATION, clean_text

URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{:05d}-of-00041.parquet"
FILES = 41
LEAD_CHARS = 1500         # the first paragraphs: what an article says first is what matters most
SKIP_TITLE = re.compile(r"^(?:List of|Lists of|Index of|Outline of|Timeline of|Glossary of|\d{4} in |"
                        r"Wikipedia:|Template:|Category:|Portal:)", re.IGNORECASE)


def lead(text):
    """The paragraphs before the first section heading, up to LEAD_CHARS."""
    kept = []
    for paragraph in clean_text(text).split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if not re.search(r"[.!?]\"?$", paragraph):     # a heading ("Early life"): the lead is over
            if kept:
                break
            continue
        kept.append(paragraph)
        if sum(len(p) for p in kept) >= LEAD_CHARS:
            break
    return "\n".join(kept)[:LEAD_CHARS * 2]


def setup(db):
    db.execute("CREATE TABLE IF NOT EXISTS articles (id INTEGER PRIMARY KEY, title TEXT, key TEXT, base TEXT, "
               "length INTEGER, disambiguation INTEGER, text BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS done (file INTEGER PRIMARY KEY)")


def add_file(db, path):
    import pyarrow.parquet as pq
    kept = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4000, columns=["title", "text"]):
        rows = []
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            if SKIP_TITLE.match(title):
                continue
            ambiguous = bool(DISAMBIGUATION.search(text[:400]))
            first = text[:3000] if ambiguous else lead(text)     # "may refer to" pages keep their list
            if len(first) < 80:
                continue
            key = title.lower()
            # length = the WHOLE article's length: it tells how important the subject is
            # ("Mercury (planet)" is a longer article than "Mercury (band)")
            rows.append((title, key, re.sub(r"\s*\(.*\)$", "", key), len(text), ambiguous,
                         zlib.compress(first.encode("utf-8"), 6)))
        db.executemany("INSERT INTO articles (title, key, base, length, disambiguation, text) VALUES (?,?,?,?,?,?)", rows)
        kept += len(rows)
    return kept


def download(url, path):
    temp = path.with_suffix(".part")
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, temp)
            temp.replace(path)
            return
        except OSError as error:
            print(f"   download failed ({error}), retrying in 30s...", flush=True)
            time.sleep(30)
    raise SystemExit("Download keeps failing: check the internet and run this again (it resumes).")


def build_index(db):
    """The search indexes. All or nothing: encyclopedia.py treats a file with a "titles"
    table as complete, so stopping halfway must not leave an empty one behind."""
    db.commit()
    db.execute("BEGIN")
    try:
        db.execute("CREATE INDEX IF NOT EXISTS by_key ON articles(key)")
        db.execute("CREATE INDEX IF NOT EXISTS by_base ON articles(base)")
        if not db.execute("SELECT name FROM sqlite_master WHERE name='titles'").fetchone():
            db.execute("CREATE VIRTUAL TABLE titles USING fts5(title, tokenize='porter unicode61')")
            db.execute("INSERT INTO titles (rowid, title) SELECT id, title FROM articles")
        db.commit()
    except BaseException:                               # (Ctrl+C too)
        db.rollback()
        raise


def main():
    start = time.time()
    socket.setdefaulttimeout(60)                        # a dead connection is an error (retried), not a freeze
    downloads = config.BIG_DATA_DIR / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.FULL_WIKIPEDIA_FILE)
    setup(db)
    done = {row[0] for row in db.execute("SELECT file FROM done")}
    for number in range(FILES):
        if number in done:
            continue
        path = downloads / f"part-{number:05d}.parquet"
        print(f"[{number + 1}/{FILES}] downloading...", flush=True)
        if not path.exists():
            download(URL.format(number), path)
        kept = add_file(db, path)
        db.execute("INSERT INTO done VALUES (?)", (number,))
        db.commit()                                     # this file is safely in: resume point
        path.unlink()
        total = db.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        print(f"   kept {kept:,} articles ({total:,} so far, {(time.time() - start) / 60:.0f} min)", flush=True)

    print("Building the search indexes...", flush=True)
    build_index(db)
    db.close()
    size = config.FULL_WIKIPEDIA_FILE.stat().st_size / 1e9
    print(f"Done: {config.FULL_WIKIPEDIA_FILE} ({size:.1f} GB) in {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    main()
