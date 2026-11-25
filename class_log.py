"""
class_log.py - the notebook for a class test (python main.py --classtest).

Everyone in class tries her, and this keeps what's needed to fix her afterwards:

    <eidith_data>/class_test/<date_time>/
        chats/visitor_003_Sara.txt   every message, her reply, and how she decided
        faulty.txt                   only the replies to look at first: she gave up,
                                     or the presenter pressed Ctrl+Shift+F
        faces.csv                    face recognition results (numbers, for tuning)
        photos/visitor_003_Sara/     face photos, ONLY from people who said yes

It's outside OneDrive and outside git, so classmates' chats and faces never leave this
laptop. "Forget me" deletes that person's chat and photos. A problem here never stops her.
"""
import re
import shutil
import threading
import time

import config

WEAK = {"fallback": "gave up", "asking": "had to ask", "reaction": "generic reaction"}


def safe_name(name):
    return re.sub(r"[^\w-]", "", str(name))[:24] or "Guest"


class ClassLog:
    def __init__(self):
        self.ready = False
        self.number = 0
        self.file = None
        self.early = []
        self.last = None
        self._lock = threading.Lock()
        if not config.CLASS_TEST:
            return
        try:
            self.folder = config.CLASS_TEST_DIR
            (self.folder / "chats").mkdir(parents=True, exist_ok=True)
            (self.folder / "photos").mkdir(exist_ok=True)
            self.ready = True
        except OSError as error:
            print(f"[class log off] {error}")

    @property
    def visitor(self):
        return f"visitor_{self.number:03}_{self.name}"

    def _write(self, path, text):
        try:
            with open(path, "a", encoding="utf-8") as log:
                log.write(text)
        except OSError as error:
            print(f"[class log] {error}")

    def note(self, text):
        """How she started (which mic, is the camera on): the first thing to check when she misheard."""
        if self.ready:
            self._write(self.folder / "session.txt", f"{time.strftime('%H:%M:%S')} {text}\n")

    def before_name(self, text):
        """What they said before she knew who they are."""
        if self.ready and text:
            self.early.append(f"{time.strftime('%H:%M:%S')} (before their name) {text}")

    def start(self, name):
        if not self.ready:
            return
        with self._lock:
            self.number += 1
            self.name = safe_name(name)
            self.file = self.folder / "chats" / f"{self.visitor}.txt"
            self.last = None
            lines = [f"=== {self.visitor}, started {time.strftime('%Y-%m-%d %H:%M:%S')} ==="] + self.early
            self.early = []
            self._write(self.file, "\n".join(lines) + "\n")

    def exchange(self, said, reply, spoken=False):
        if not (self.ready and self.file):
            return
        how = "spoke" if spoken else "typed"
        weak = WEAK.get(reply.source)
        tag = f"[{reply.intent} | {reply.source} | {reply.confidence:.2f}]"
        with self._lock:
            self.last = (said, reply.text, tag)
            self._write(self.file, f"{time.strftime('%H:%M:%S')} YOU ({how}): {said}\n"
                                   f"         EIDITH: {reply.text}\n         {tag}{'  <-- ' + weak if weak else ''}\n")
            if weak:
                self._fault(weak, said, reply.text, tag)

    def _fault(self, why, said, answer, tag):
        self._write(self.folder / "faulty.txt", f"{self.visitor} | {why} | YOU: {said} | EIDITH: {answer} | {tag}\n")

    def flag(self):
        """Ctrl+Shift+F: the presenter saw a bad reply. Returns True if there was one to mark."""
        if not (self.ready and self.last):
            return False
        with self._lock:
            said, answer, tag = self.last
            self._write(self.file, "         *** MARKED AS A BAD REPLY ***\n")
            self._fault("MARKED BAD", said, answer, tag)
        return True

    def face(self, outcome, distance=None):
        if not self.ready:
            return
        path = self.folder / "faces.csv"
        head = "" if path.exists() else "time,outcome,distance\n"
        number = "" if distance is None else f"{distance:.1f}"
        self._write(path, f"{head}{time.strftime('%H:%M:%S')},{outcome},{number}\n")

    def keep_photos(self, source):
        """This person said yes: a copy of their face photos, kept after the 10-minute limit."""
        if not (self.ready and self.file):
            return
        try:
            shutil.copytree(source, self.folder / "photos" / self.visitor, dirs_exist_ok=True)
        except OSError as error:
            print(f"[class log] {error}")

    def forget_photos(self):
        if self.ready and self.file:
            shutil.rmtree(self.folder / "photos" / self.visitor, ignore_errors=True)

    def forget(self):
        """'Forget me': their chat, their photos and their lines in faulty.txt are deleted."""
        if not (self.ready and self.file):
            return
        with self._lock:
            try:
                self.file.unlink(missing_ok=True)
                shutil.rmtree(self.folder / "photos" / self.visitor, ignore_errors=True)
                faulty = self.folder / "faulty.txt"
                if faulty.exists():
                    keep = [l for l in faulty.read_text(encoding="utf-8").splitlines(True) if not l.startswith(self.visitor + " |")]
                    faulty.write_text("".join(keep), encoding="utf-8")
            except OSError as error:
                print(f"[class log] {error}")
            self.file, self.last = None, None
