"""
build_encyclopedia.py - build Eidith's encyclopedia (one time, ~2 minutes).

    python tools/build_encyclopedia.py

Needs (from tools/download_datasets.py):
- Simple English Wikipedia: ~242,000 articles in easy English
- WordNet: ~150,000 English words with their meanings

Output: models/encyclopedia.db, one SQLite database file:
- articles: title + text (compressed with zlib: ~3x smaller)
- titles:   a full-text search index of the titles ("einstein" finds
            "Albert Einstein")
- words:    WordNet definitions ("curious" -> "eager to investigate and learn")

SQLite is built into Python, so Eidith (and the Raspberry Pi) only need this
one file to use it: pyarrow and nltk are only needed here, to build it.
"""
import re
import sqlite3
import sys
import time
import zipfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

WIKI_FILE = config.EXTERNAL_DIR / "simplewiki" / "simplewiki-20231101.parquet"
WORDNET_ZIP = config.EXTERNAL_DIR / "wordnet" / "wordnet.zip"
MAX_CHARS = 8000          # the start of each article is enough to talk about it (the median is 514)
DISAMBIGUATION = re.compile(r"^[^\n]{0,80}\b(?:may (?:also )?(?:mean|refer to)|can (?:also )?(?:mean|refer to)|"
                            r"is the name of (?:several|many|different))\b", re.IGNORECASE)


def clean_text(text):
    """Keep paragraphs; drop the lists of links at the end ('Related pages', 'Other websites')."""
    text = re.split(r"\n(?:Related pages|Other websites|References|Notes|Sources|Gallery)\s*\n", text)[0]
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:MAX_CHARS]


def build_articles(db):
    import pyarrow.parquet as pq
    table = pq.read_table(WIKI_FILE, columns=["title", "text"])
    rows = []
    for title, text in zip(table.column("title").to_pylist(), table.column("text").to_pylist()):
        text = clean_text(text)
        if len(text) < 40:
            continue
        key = title.lower()
        base = re.sub(r"\s*\(.*\)$", "", key)                  # "python (programming language)" -> "python"
        rows.append((title, key, base, len(text), bool(DISAMBIGUATION.search(text)),
                     zlib.compress(text.encode("utf-8"), 6)))
    db.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT, key TEXT, base TEXT, "
               "length INTEGER, disambiguation INTEGER, text BLOB)")
    db.executemany("INSERT INTO articles (title, key, base, length, disambiguation, text) VALUES (?,?,?,?,?,?)", rows)
    db.execute("CREATE INDEX by_key ON articles(key)")
    db.execute("CREATE INDEX by_base ON articles(base)")
    # Full-text search over titles. "porter" = word stems: "planets" finds "planet"
    db.execute("CREATE VIRTUAL TABLE titles USING fts5(title, tokenize='porter unicode61')")
    db.execute("INSERT INTO titles (rowid, title) SELECT id, title FROM articles")
    return len(rows), sum(r[4] for r in rows)


def build_words(db):
    import nltk
    folder = WORDNET_ZIP.parent                      # nltk wants <data folder>/corpora/wordnet/
    if not (folder / "corpora" / "wordnet" / "data.noun").exists():
        with zipfile.ZipFile(WORDNET_ZIP) as z:
            z.extractall(folder / "corpora")
    nltk.data.path.insert(0, str(folder))            # nltk only reads from its registered data folders
    from nltk.corpus import wordnet
    kinds = {"n": "noun", "v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
    rows = []
    for word in wordnet.all_lemma_names():
        if not re.fullmatch(r"[a-z][a-z' -]*", word.replace("_", " ")):
            continue
        # synsets come most common meaning first: keep the top 3
        for rank, synset in enumerate(wordnet.synsets(word)[:3]):
            examples = synset.examples()
            rows.append((word.replace("_", " "), rank, kinds[synset.pos()], synset.definition(),
                         examples[0] if examples else None))
    db.execute("CREATE TABLE words (word TEXT, rank INTEGER, kind TEXT, definition TEXT, example TEXT)")
    db.executemany("INSERT INTO words VALUES (?,?,?,?,?)", rows)
    db.execute("CREATE INDEX by_word ON words(word)")
    return len({r[0] for r in rows})


def main():
    start = time.time()
    config.MODELS_DIR.mkdir(exist_ok=True)
    temp = config.ENCYCLOPEDIA_FILE.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    articles, ambiguous = build_articles(db)
    print(f"Articles: {articles:,} ({ambiguous:,} are 'X may mean...' pages)  {time.time() - start:.0f}s")
    words = build_words(db)
    print(f"Words with definitions: {words:,}  {time.time() - start:.0f}s")
    db.commit()
    db.execute("VACUUM")
    db.close()
    temp.replace(config.ENCYCLOPEDIA_FILE)       # swap in only when complete
    print(f"Saved {config.ENCYCLOPEDIA_FILE} ({config.ENCYCLOPEDIA_FILE.stat().st_size / 1e6:.0f} MB) "
          f"in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
