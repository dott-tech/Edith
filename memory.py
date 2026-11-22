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
from datetime import date

from storage import load_json, save_json


class Memory:
    def __init__(self, path):
        self.path = path
        self.people = load_json(path, {})

    def save(self):
        try:
            save_json(self.path, self.people)
        except OSError as error:             # a full disk never stops her talking
            print(f"[memory] couldn't save: {error}")

    def knows(self, name):
        return name.lower() in self.people

    def closest(self, name):
        """A SPOKEN name may be spelled differently each time ("Sara" / "Sarah"):
        if it's almost the same as someone she knows, it's probably them."""
        import difflib
        if self.knows(name):
            return name
        match = difflib.get_close_matches(name.lower(), list(self.people), n=1, cutoff=0.8)
        return self.people[match[0]]["name"] if match else name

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

    def forget(self, name):
        """'Forget me': delete everything about this person (only after they confirmed)."""
        removed = self.people.pop(name.lower(), None) is not None
        self.save()
        return removed

    def start_visit(self, profile):
        """Call once at the start of each conversation."""
        profile["times_talked"] += 1
        profile["last_seen"] = date.today().isoformat()
        self.save()
