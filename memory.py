"""
memory.py - Eidith's long-term memory about each person.

Everything is stored in data/memory.json, one entry per person, e.g.:
    "ali": {
        "name": "Ali",
        "first_met": "2026-11-14",
        "last_seen": "2026-11-20",
        "times_talked": 7,
        "last_mood": "tired",
        "last_mood_type": "bad",
        "facts": {"favorite food": "pizza", "hobby": "football"}
    }
The file is saved after every change, so nothing is lost if the program stops.
"""
import json
import os
from datetime import date


class Memory:
    def __init__(self, path):
        self.path = path
        self.people = self._load()

    def _load(self):
        if not self.path.exists():
            return {}
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            # Never crash during a demo because of a broken file:
            # keep a copy of it and start with an empty memory.
            backup = self.path.with_suffix(".broken.json")
            os.replace(self.path, backup)
            print(f"[memory] memory file was damaged, moved it to {backup.name}")
            return {}

    def save(self):
        """Write to a temporary file first, then swap it in.
        That way a crash mid-save can't leave a half-written memory file."""
        self.path.parent.mkdir(exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(self.people, f, indent=2, ensure_ascii=False)
        os.replace(temp, self.path)

    def knows(self, name):
        return name.lower() in self.people

    def get_or_create(self, name):
        """Return this person's profile, creating a new one if needed."""
        key = name.lower()
        if key not in self.people:
            today = date.today().isoformat()
            self.people[key] = {
                "name": name,
                "first_met": today,
                "last_seen": today,
                "times_talked": 0,
                "last_mood": None,
                "last_mood_type": None,
                "facts": {},
            }
        return self.people[key]

    def start_visit(self, profile):
        """Call once at the start of each conversation."""
        profile["times_talked"] += 1
        profile["last_seen"] = date.today().isoformat()
        self.save()
