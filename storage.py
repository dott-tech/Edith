"""
storage.py - safe reading and writing of Eidith's JSON files.

Used for memory.json, learned.json and taught_knowledge.json.
- save_json writes to a temporary file first, then swaps it in, so a crash
  in the middle of saving can never leave a half-written file.
- load_json never crashes on a damaged file: it moves the file aside and
  starts fresh, because a robot that won't start during a demo is the worst.
"""
import json
import os


def load_json(path, default):
    if not path.exists():
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        backup = path.with_suffix(".broken.json")
        os.replace(path, backup)
        print(f"[storage] {path.name} was damaged, moved it to {backup.name}")
        return default


def save_json(path, data):
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(temp, path)
