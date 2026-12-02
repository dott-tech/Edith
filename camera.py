"""
camera.py - Edith's eyes on the real world (phase 6): she sees faces and learns
to recognize the people she talks to. Everything runs on this laptop, with OpenCV.

Three jobs:
1. FIND faces in each picture: YuNet, OpenCV's small neural-network face
   detector (cv2.FaceDetectorYN, a 230 KB model: tools/download_face_model.py).
   Measured on this laptop's webcam: it found the face in 172 of 174 frames,
   4.5 ms each. The classic Haar cascade (Viola & Jones, 2001: light/dark
   patterns like "eyes darker than cheeks") found it in only 4-63% of frames,
   because it needs a face looking straight at it in even light. Haar is still
   the backup if the YuNet file is missing.
2. FOLLOW the face: where the face is in the picture becomes where her eyes look
   (look() -> face.py), so she looks at you, and a face appearing wakes her up.
3. RECOGNIZE who it is: LBPH (Local Binary Patterns Histograms). For every pixel,
   compare it to its 8 neighbours: brighter or darker? That gives an 8-bit
   pattern (edges, spots, corners). The face is cut into an 8x8 grid and each
   cell's patterns are counted (a histogram). Two faces are compared by how
   different their histograms are: a DISTANCE (small = same person). It's
   trained here, on photos taken here, only of people who said yes.

Face photos: faces/<name>/ (small 100x100 grey crops), and the trained
recognizer: faces/faces.yml. Personal data: only on this laptop, never in git,
and "forget me" deletes them.

The camera runs in its own thread and NEVER crashes Edith: no camera, no
OpenCV, a camera unplugged mid-demo -> she just doesn't see (ready = False),
and everything else works as before.

Try it:  python camera.py   (shows what she sees: the face box, the name and the distance)
"""
import shutil
import threading
import time
from collections import Counter

import config

try:
    import cv2
    import numpy as np
except ImportError:          # OpenCV is optional: without it Edith simply can't see
    cv2 = None

CROP = 100                   # face photos are 100x100 pixels, grey


class Camera:
    def __init__(self):
        self.ready = False
        self.problem = None
        self.frame = None            # the latest picture (for python camera.py)
        self.box = None              # the biggest face: (x, y, w, h) in the picture
        self.size = (640, 480)
        self.seen_at = 0.0           # when a face was last seen
        self.first_seen = None       # when the current face appeared (None = no face now)
        self._crop = None            # the biggest face, cut out and ready for LBPH
        self._lock = threading.Lock()
        self._stop = False
        self._names = []             # label number -> name, for the recognizer
        self.recognizer = None
        self.faces = []              # every face in the picture, biggest first (the live panel)
        self.live = None             # event mode: (name, match %) of the biggest face right now
        self.guests = {}             # event mode: visitors who said yes: key -> name, when
        self.enrolling = None        # (photos taken, photos wanted) while she learns a face
        self.presenter_fresh = False # did the presenter refresh their face in today's light?
        self._recent = []            # the last few guesses, so the label doesn't flicker
        self._picture = None         # the last preview picture
        self._frames = 0
        self._model_lock = threading.Lock()
        if not config.CAMERA_ENABLED:
            self.problem = "CAMERA_ENABLED is False in config.py"
        elif cv2 is None:
            self.problem = "OpenCV is not installed (pip install opencv-contrib-python)"
        elif not hasattr(cv2, "face"):
            self.problem = "OpenCV has no face recognizer: install opencv-contrib-python, not opencv-python"
        else:
            self._detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self._yunet = None
            if config.FACE_DETECTOR_FILE.exists():
                try:
                    self._yunet = cv2.FaceDetectorYN.create(str(config.FACE_DETECTOR_FILE), "", (320, 240),
                                                            config.FACE_DETECT_SCORE, 0.3, 50)
                except Exception as error:          # an old OpenCV: the Haar cascade instead
                    print(f"[camera] YuNet unavailable ({error}), using the Haar cascade")
            self._load_recognizer()

    # ---------- What main.py and face.py call ----------

    def start(self):
        """Open the camera in its own thread. Returns True if it works."""
        if self.problem:
            return False
        started = threading.Event()
        threading.Thread(target=self._run, args=(started,), daemon=True).start()
        started.wait(timeout=8)
        return self.ready

    def sees_face(self, for_seconds=0.0):
        """Is someone in front of her (for at least `for_seconds`)?"""
        if not self.ready or self.first_seen is None or time.monotonic() - self.seen_at > 0.6:
            return False
        return time.monotonic() - self.first_seen >= for_seconds

    def look(self):
        """Where her eyes should look: (x, y) from -1 to 1, or None if nobody's there.
        The camera faces you, so your right is the picture's left: x is flipped."""
        if not self.sees_face():
            return None
        x, y, w, h = self.box
        width, height = self.size
        look_x = (x + w / 2) / width * 2 - 1
        look_y = (y + h / 2) / height * 2 - 1
        return ((look_x if config.CAMERA_MIRROR else -look_x), look_y * 0.8)

    def recognize(self, seconds=1.5):
        """Who is it? Looks at the face for `seconds`. Returns (name, distance): the name most
        frames point to, and its MEDIAN distance (one frame jumps around a lot on a webcam:
        measured 60-111 for the same person). (None, None) if she has nothing to go on.
        main.py decides: very close = "I know you", close = "is that you?", else ask the name."""
        with self._model_lock:
            recognizer, known = self.recognizer, self._names     # (a guest's photos may expire meanwhile)
        if not (self.ready and recognizer and known):
            return None, None
        votes, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            crop = self._take_crop()
            if crop is not None:
                label, distance = recognizer.predict(crop)
                votes.append((known[label], distance))
            time.sleep(0.1)
        if len(votes) < 4:
            return None, None
        name, count = Counter(n for n, _ in votes).most_common(1)[0]
        if count < len(votes) * 0.6:                 # most frames must point to the same person
            return None, None
        distances = sorted(d for n, d in votes if n == name)
        return name, distances[len(distances) // 2]

    def closest(self):
        """For tuning: (name, distance) of the closest known face right now, or None."""
        crop = self._take_crop()
        if crop is None or not (self.recognizer and self._names):
            return None
        label, distance = self.recognizer.predict(crop)
        return self._names[label], distance

    def knows(self, name):
        return (config.FACES_DIR / name.lower()).is_dir()

    def enroll(self, name, photos=None, seconds=6.0):
        """Take face photos of `name` (only after they said yes!) and retrain.
        Returns how many photos were saved."""
        if not self.ready:
            return 0
        photos = photos or config.FACE_PHOTOS
        folder = config.FACES_DIR / name.lower()
        folder.mkdir(parents=True, exist_ok=True)
        numbers = [int(f.stem) for f in folder.glob("*.png") if f.stem.isdigit()]
        saved, end = (max(numbers) + 1 if numbers else 0), time.monotonic() + seconds
        taken = 0
        self.enrolling = (0, photos)
        while taken < photos and time.monotonic() < end:
            crop = self._take_crop()
            if crop is not None:
                cv2.imwrite(str(folder / f"{saved + taken:03}.png"), crop)
                taken += 1
                self.enrolling = (taken, photos)
            time.sleep(seconds / photos / 2)        # spread out: different angles and expressions
        self.enrolling = None
        if taken:
            self.train()
        elif not any(folder.iterdir()):
            folder.rmdir()
        return taken

    def learn_more(self, name, photos=8):
        """She's sure it's `name` (they said so): add a few NEW photos in the background, so
        her picture of them grows over visits (other light, other angles). LBPH trained on 20
        photos from one moment was measured drifting from distance 65 to 88 in 15 minutes.
        Keeps the newest FACE_MAX_PHOTOS per person. Only for people who already said yes."""
        if not (self.ready and self.knows(name)):
            return

        def work():
            self.enroll(name, photos=photos, seconds=4.0)
            folder = config.FACES_DIR / name.lower()
            old = sorted(folder.glob("*.png"), key=lambda f: f.stat().st_mtime)[:-config.FACE_MAX_PHOTOS]
            for photo in old:
                photo.unlink()
            if old:
                self.train()
        threading.Thread(target=work, daemon=True).start()

    def forget(self, name):
        """'Forget me': delete their face photos and retrain without them."""
        if config.EVENT_MODE and name.lower() == config.EVENT_PRESENTER:
            return                                # a visitor saying "im dott" can't remove the presenter
        self.guests.pop(name.lower(), None)
        self._recent = []
        folder = config.FACES_DIR / name.lower()
        if folder.is_dir():
            shutil.rmtree(folder)
            self.train()

    # ---------- Event mode: guests who said yes ----------

    def is_guest(self, name):
        return name.lower() in self.guests

    def is_known(self, name):
        """Event mode: someone whose face was saved before (they said yes then), not a guest."""
        key = name.lower()
        return config.EVENT_MODE and key in config.EVENT_KNOWN_PEOPLE and key not in self.guests and self.knows(key)

    def enroll_guest(self, name):
        """A visitor said yes: learn their face for EVENT_GUEST_MINUTES. Only the newest few are kept."""
        key = name.lower()
        if key == config.EVENT_PRESENTER:
            return 0
        self.forget(key)                          # a second "Sara" replaces the first
        taken = self.enroll(key)
        if taken < config.FACE_PHOTOS // 2:       # not enough to be useful (or reliable)
            self.forget(key)
            return 0
        self.guests[key] = {"name": name, "at": time.monotonic()}
        while len(self.guests) > config.EVENT_MAX_GUESTS:
            self.forget(min(self.guests, key=lambda k: self.guests[k]["at"]))
        return taken

    def relearn_presenter(self):
        """Ctrl+Shift+L at the event: fresh photos of the presenter, in THIS room's light. Measured
        on the saved photos: the same day a face is ~58 away, days later ~92, too close to a
        stranger. Only the temporary copy changes; the real faces/ folder is never touched."""
        folder = config.FACES_DIR / config.EVENT_PRESENTER
        old = list(folder.glob("*.png"))
        taken = self.enroll(config.EVENT_PRESENTER)
        if taken < config.FACE_PHOTOS // 2:
            return 0
        for photo in old:
            photo.unlink()
        self.train()
        self.presenter_fresh = True
        return taken

    def expire_guests(self):
        """Delete every guest's photos once their time is up."""
        limit = time.monotonic() - config.EVENT_GUEST_MINUTES * 60
        for key in [k for k, guest in self.guests.items() if guest["at"] < limit]:
            self.forget(key)

    def display_name(self, key):
        return self.guests[key]["name"] if key in self.guests else key.title()

    def preview(self, width):
        """For the live panel in her window: a small mirrored picture, the face boxes and the
        label. Only drawn on the screen: this picture is never written anywhere."""
        frame = self.frame
        if frame is None or not self.ready:
            return None
        height = int(width * frame.shape[0] / frame.shape[1])
        if self._picture is None or self._picture[0] is not frame or self._picture[1] != width:
            small = cv2.cvtColor(cv2.flip(cv2.resize(frame, (width, height)), 1), cv2.COLOR_BGR2RGB)
            self._picture = (frame, width, small.tobytes())
        scale = width / frame.shape[1]
        boxes = [] if not self.sees_face() else [(width - (x + w) * scale, y * scale, w * scale, h * scale)
                                                 for x, y, w, h in self.faces]
        return {"pixels": self._picture[2], "size": (width, height), "boxes": boxes,
                "live": self.live if boxes else None, "enrolling": self.enrolling}

    def _update_live(self, crop):
        """Who the biggest face looks like, steadied over the last few frames."""
        with self._model_lock:
            recognizer, known = self.recognizer, self._names
        if not (recognizer and known):
            self.live = None
            return
        label, distance = recognizer.predict(crop)
        self._recent = (self._recent + [(known[label], distance)])[-5:]
        name = Counter(n for n, _ in self._recent).most_common(1)[0][0]
        distances = sorted(d for n, d in self._recent if n == name)
        middle = distances[len(distances) // 2]
        if len(self._recent) < 3 or middle > config.EVENT_FACE_ASK or \
                (name != config.EVENT_PRESENTER and name not in self.guests and not self.is_known(name)):
            self.live = None
            return
        percent = int(max(0, min(99, (config.EVENT_FACE_ASK + 25 - middle) / 70 * 100)))   # 40 -> 99%, 110 -> 0%
        self.live = (self.display_name(name), percent)

    def train(self):
        """Train LBPH on every photo in faces/ (a second or two for a few people)."""
        if cv2 is None or not hasattr(cv2, "face"):
            return
        images, labels, names = [], [], []
        for folder in sorted(p for p in config.FACES_DIR.glob("*") if p.is_dir()):
            photos = sorted(folder.glob("*.png"))
            if not photos:
                continue
            names.append(folder.name)
            for photo in photos:
                images.append(cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE))
                labels.append(len(names) - 1)
        model = config.FACES_DIR / "faces.yml"
        if not images:
            with self._model_lock:
                self.recognizer, self._names = None, []
            model.unlink(missing_ok=True)
            (config.FACES_DIR / "names.txt").unlink(missing_ok=True)
            return
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(images, np.array(labels))
        recognizer.write(str(model))
        (config.FACES_DIR / "names.txt").write_text("\n".join(names), encoding="utf-8")
        with self._model_lock:
            self.recognizer, self._names = recognizer, names

    def close(self):
        self._stop = True

    # ---------- Inside ----------

    def _load_recognizer(self):
        model, names = config.FACES_DIR / "faces.yml", config.FACES_DIR / "names.txt"
        if model.exists() and names.exists():
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(str(model))
                self._names = names.read_text(encoding="utf-8").split("\n")
            except Exception:
                self.train()                      # the file is broken: build it again from the photos
        elif config.FACES_DIR.is_dir():
            self.train()

    def _take_crop(self):
        """The current face, if it's fresh (seen in the last 0.3 s)."""
        with self._lock:
            if self._crop is None or time.monotonic() - self.seen_at > 0.3:
                return None
            crop, self._crop = self._crop, None   # each crop is used once (no 20 copies of one frame)
            return crop

    def _open(self):
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") and config.CAMERA_DSHOW else cv2.CAP_ANY
        camera = cv2.VideoCapture(config.CAMERA_INDEX, backend)
        ok = camera.isOpened() and camera.read()[0]
        if not ok:
            camera.release()
            return None
        return camera

    def _run(self, started):
        camera = self._open()
        if camera is None:
            self.problem = f"camera {config.CAMERA_INDEX} didn't open (in use by another app, or unplugged?)"
            started.set()
            return
        self.ready = True
        started.set()
        failures = 0
        while not self._stop:
            ok, frame = camera.read()
            if not ok:                            # unplugged? try to reopen, quietly, every 2 s
                failures += 1
                if failures >= 10:
                    camera.release()
                    time.sleep(2)
                    camera = self._open() or camera
                    failures = 0
                time.sleep(0.05)
                continue
            failures = 0
            self._look_for_faces(frame)
            time.sleep(1 / config.CAMERA_FPS)
        camera.release()
        self.ready = False

    def _look_for_faces(self, frame):
        """Find the biggest face (the person closest to her) and cut it out for LBPH."""
        height, width = frame.shape[:2]
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (320, int(320 * height / width))                     # half size: 4x faster to search
        scale = width / 320
        if self._yunet is not None:
            self._yunet.setInputSize(size)
            _, found = self._yunet.detect(cv2.resize(frame, size))   # YuNet reads the colour picture
            faces = [] if found is None else [f[:4] for f in found]
        else:
            faces = self._detector.detectMultiScale(cv2.equalizeHist(cv2.resize(grey, size)), scaleFactor=1.1,
                                                    minNeighbors=4, minSize=(28, 28))
        now = time.monotonic()
        self.frame, self.size = frame, (width, height)
        if len(faces) == 0:
            if now - self.seen_at > 0.6:
                self.first_seen = None            # nobody there any more
                self.faces, self.live, self._recent = [], None, []
            return
        self.faces = [tuple(int(v * scale) for v in f) for f in sorted(faces, key=lambda f: -f[2] * f[3])]
        x, y, w, h = (int(v * scale) for v in max(faces, key=lambda f: f[2] * f[3]))
        x, y = max(0, x), max(0, y)                       # a face at the edge: keep the box inside the picture
        w, h = min(w, width - x), min(h, height - y)
        if w < 20 or h < 20:
            return
        crop = cv2.equalizeHist(cv2.resize(grey[y:y + h, x:x + w], (CROP, CROP)))   # same light level every time
        with self._lock:
            self.box, self._crop, self.seen_at = (x, y, w, h), crop, now
            if self.first_seen is None:
                self.first_seen = now
        self._frames += 1
        if config.EVENT_MODE and self._frames % 3 == 0 and self.enrolling is None:
            try:
                self._update_live(crop)
            except Exception:                     # the label is a bonus: never stop the camera for it
                self.live = None


if __name__ == "__main__":
    # See what she sees: the face box, who she thinks it is, and the LBPH distance
    # (to tune FACE_MATCH_DISTANCE: note the distance for you, and for someone she
    # doesn't know, and put the setting in between)
    eye = Camera()
    if not eye.start():
        raise SystemExit(f"No camera: {eye.problem}")
    print("Showing the camera. Press Q in the window to stop.")
    label = "?"
    while True:
        if eye.frame is not None:
            picture = eye.frame.copy()
            if eye.sees_face():
                match = eye.closest()
                if match:
                    name, distance = match
                    sure = distance <= config.FACE_MATCH_DISTANCE
                    label = f"{name if sure else '?'}  (closest: {name}, distance {distance:.0f})"
                x, y, w, h = eye.box
                cv2.rectangle(picture, (x, y), (x + w, y + h), (255, 190, 0), 2)
                cv2.putText(picture, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 190, 0), 2)
            cv2.imshow("What Edith sees", picture)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    eye.close()
