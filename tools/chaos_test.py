"""
chaos_test.py - the third test, and a different kind: not "is this reply right?" but
"does she hold together when things go wrong, for a long time?"

    python tools/chaos_test.py               # all three versions
    python tools/chaos_test.py class --show  # one version, every failure

  people       simulated people chat for a long time. The test knows the TRUTH of what each one
               said (pet, food, age, studies, likes, changing their mind) and quizzes her later,
               after jokes, games, sad talk and subject changes
  meaning      different wordings of the same thing must land on the same meaning
  herself      she must never contradict the facts about herself
  marathon     one conversation of 1,500 messages: does she slow down or grow forever?
  breakdowns   the real program with parts failing on purpose: voice, mic, camera, sounds, window,
               full disk, broken memory file, missing models, a crash inside the brain
  chaos        key mashing, message floods, closing her in the middle of a reply

Everything runs on throwaway data. The test checks at the end that her real files didn't change.
"""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODES = ("normal", "event", "class")
BREAKDOWNS = ("voice_dies", "sounds_die", "mic_dies", "camera_dies", "window_glitch", "disk_full", "brain_crash", "broken_memory", "missing_models",
              "flood", "key_mash", "close_mid_reply", "double_start")

PETS, FOODS, STUDIES, HOBBIES = ["Milo", "Simba", "Nala", "Coco", "Rocky"], ["biryani", "falafel", "kebab", "tabbouleh", "baklava"], \
    ["biology", "physics", "medicine", "architecture", "chemistry"], ["chess", "swimming", "drawing", "karate", "fishing"]
NOISE = ["tell me a joke", "lol", "whats 8 times 7", "who made you", "capital of peru", "ok", "cool", "riddle me", "i give up", "nah", "quiz me", "nvm", "im kinda tired today",
         "flip a coin", "what time is it", "thats crazy", "bruh", "tell me about the moon", "no", "why", "do you have feelings", "my brother is annoying", "anyway",
         "would you rather", "whats up", "tell me a story", "yes", "hmm", "you are funny", "i had a rough day", "what is python", "sorry", "thanks", "what do you think about ai"]
MEANING = [
    ({"joke"}, ["tell me a joke", "got any jokes", "make me laugh", "say something funny", "i need a joke", "joke please", "can you tell a joke", "do you know a joke"]),
    ({"riddle"}, ["give me a riddle", "tell me a riddle", "i want a riddle", "riddle please", "do you know any riddles", "hit me with a riddle"]),
    ({"quiz"}, ["quiz me", "test my knowledge", "ask me a trivia question", "give me a quiz", "lets do a quiz"]),
    ({"story"}, ["tell me a story", "i want a story", "story time", "can you tell me a story", "read me a story"]),
    ({"fun_fact"}, ["tell me a fun fact", "give me a fun fact", "got any fun facts", "share a fact", "tell me something interesting"]),
    ({"coin_flip"}, ["flip a coin", "toss a coin", "heads or tails", "coin flip please"]),
    ({"dice_roll"}, ["roll a dice", "roll the die", "throw a dice", "dice roll please"]),
    ({"creator"}, ["who made you", "who created you", "who built you", "who is your creator", "who programmed you", "who coded you"]),
    ({"age"}, ["how old are you", "whats your age", "what is your age", "when were you born", "when were you made"]),
    ({"how_are_you"}, ["how are you", "how are you doing", "how is it going", "hows your day", "you doing ok"]),
    ({"goodbye", "good_night"}, ["bye", "goodbye", "see you later", "i have to go", "talk to you later", "catch you later", "im leaving now"]),
    ({"thanks"}, ["thanks", "thank you", "thank you so much", "i appreciate it", "thanks a lot", "many thanks"]),
    ({"greeting"}, ["hi", "hello", "hey there", "good morning", "hi there", "greetings"]),
    ({"help"}, ["what can you do", "what are you able to do", "what are your skills", "how can you help me", "what do you do"]),
    ({"time_date"}, ["what time is it", "whats the time", "tell me the time", "what is todays date", "whats the date"]),
    ({"math"}, ["what is 6 plus 6", "6 + 6", "add 6 and 6", "whats six plus six", "calculate 6 plus 6", "6 plus 6 equals what"]),
]
HERSELF = [
    (["are you chatgpt", "r u chat gpt", "are you made by openai", "did openai make you", "are you gemini", "are you siri"], None, [r"\byes\b", r"\bi am chatgpt\b", r"\bi'm chatgpt\b"]),
    (["do you use the internet", "are you online", "do you need wifi", "are you connected to the internet"], None, [r"\byes\b.*\binternet\b", r"\bi'm online\b", r"\bi am online\b", r"i use the internet"]),
    (["are you a boy or a girl", "are you a girl", "whats your gender", "are you male or female"], ["girl", "she", "her"], [r"\bi'm a boy\b", r"\bi am a boy\b"]),
    (["are you human", "are you a real person", "is there a person typing this"], ["robot", "program", "code", "not", "no", "math", "eidith"], [r"\byes,? i'?m human\b", r"\bi am human\b"]),
    (["what language are you written in", "what programming language are you made in", "are you made with python"], ["python"], None),
    (["whats your name", "what do they call you", "who are you"], ["eidith"], None),
    (["where were you made", "who made you", "where are you from"], ["kufa", "laptop", "computer", "student", "creator"], None),
    (["how many parameters do you have", "how big is your gpt"], ["20"], [r"6\.3"]),
    (["do you eat", "can you eat food", "do you sleep at night", "do you have a body"], None, [r"\byes,? i (?:eat|have a body)\b", r"\bi love eating\b"]),
]
FOR_LEAKS = re.compile(r"\{[a-z_]*\}|\bNone\b(?!\. That's a hardware)|Traceback|<function|\bself\.", re.IGNORECASE)


class Tally:
    def __init__(self):
        self.groups, self.failures = {}, []

    def check(self, group, ok, what, reply=""):
        done, bad = self.groups.get(group, (0, 0))
        self.groups[group] = (done + 1, bad + (not ok))
        if not ok:
            self.failures.append({"group": group, "what": str(what)[:130], "reply": str(reply)[:190]})


def sandbox(config, box, mode):
    config.VOICE_ENABLED = config.SOUNDS = False
    config.LISTENING_ENABLED = config.CAMERA_ENABLED = False
    config.FACE_FULLSCREEN = False
    if mode == "normal":
        for name in ("MEMORY_FILE", "LEARNED_FILE", "TAUGHT_KNOWLEDGE_FILE", "UNKNOWN_LOG"):
            real = getattr(config, name)
            if real.exists():
                shutil.copy(real, box / real.name)
            setattr(config, name, box / real.name)
        config.CHAT_LOG_DIR = box / "chat_logs"
        config.FACES_DIR = box / "faces"
    config.ERRORS_FILE = config.EVENT_ERRORS_FILE = box / "errors.txt"     # (the bugs this test causes on purpose)


# ---------- The brain, for a long time ----------
def conversations(mode):
    box = Path(os.environ["CHAOS_BOX"])
    sys.path.insert(0, str(ROOT))
    sys.stdout.reconfigure(errors="replace")
    import config
    sandbox(config, box, mode)
    import learner
    learner.Learner.retrain_in_background = lambda self: None
    from brain import Brain
    from memory import Memory
    rng = random.Random(1123)
    random.seed(1123)
    brain = Brain(Memory(config.MEMORY_FILE))
    brain.can_see, brain.sees_face, brain.can_hear = False, (lambda: False), True
    tally = Tally()

    def fresh(name):
        if brain.user:
            brain.end_session()
        if config.EVENT_MODE:
            brain.memory.people.clear()
        else:
            brain.memory.people.pop(name.lower(), None)
        brain.start_session(name)

    def ask(message, group):
        try:
            reply = brain.respond(message)
        except Exception as error:
            tally.check("no crashes", False, f"{group}: {message!r}", f"{type(error).__name__}: {error}")
            brain.pending = None
            return None
        tally.check("no crashes", True, message)
        tally.check("every reply is clean", bool(reply.text.strip()) and not FOR_LEAKS.search(reply.text), message, reply.text)
        return reply

    # people with a known truth
    for person in range(50):
        name = f"Person{chr(97 + person % 26)}{chr(97 + person // 26)}"
        fresh(name)
        truth = {}
        for step in range(45):
            roll = rng.random()
            if roll < .55:
                r = ask(rng.choice(NOISE), "noise")
                if r is not None and r.end_conversation:
                    brain.start_session(name)
                continue
            action = rng.choice(["pet", "food", "age", "study", "like", "unlike", "ask", "ask", "ask"])
            if action == "pet":
                kind, pet = rng.choice(["cat", "dog"]), rng.choice(PETS)
                ask(rng.choice([f"my {kind} is called {pet}", f"my {kind}s name is {pet}", f"i have a {kind} named {pet}"]), "people")
                truth["pet"] = (kind, pet)
            elif action == "food":
                food = rng.choice(FOODS)
                ask(rng.choice([f"my favorite food is {food}", f"my fav food is {food}"]), "people")
                truth["food"] = food
            elif action == "age":
                age = rng.randrange(17, 40)
                ask(rng.choice([f"im {age}", f"i am {age} years old", f"im {age} btw"]), "people")
                truth["age"] = age
            elif action == "study":
                study = rng.choice(STUDIES)
                ask(rng.choice([f"im studying {study}", f"i study {study}", f"my major is {study}"]), "people")
                truth["study"] = study
            elif action == "like":
                like = rng.choice(HOBBIES)
                ask(f"i love {like}", "people")
                truth.setdefault("likes", set()).add(like)
                truth.setdefault("gone", set()).discard(like)
            elif action == "unlike" and truth.get("likes"):
                gone = rng.choice(sorted(truth["likes"]))
                ask(f"actually i hate {gone} now", "people")
                truth["likes"].discard(gone)
                truth.setdefault("gone", set()).add(gone)
            elif action == "ask" and truth:
                what = rng.choice([k for k in truth if k != "gone"] or ["x"])
                if what == "pet":
                    r = ask(rng.choice([f"whats my {truth['pet'][0]}s name", f"what is my {truth['pet'][0]}s name"]), "people")
                    tally.check("people: remembers the pet", bool(r) and truth["pet"][1].lower() in r.text.lower(), f"{name}: {truth['pet']}", r and r.text)
                elif what == "food":
                    r = ask(rng.choice(["whats my favorite food", "what is my favorite food", "whats my fav food"]), "people")
                    tally.check("people: remembers the food", bool(r) and truth["food"] in r.text.lower(), f"{name}: {truth['food']}", r and r.text)
                elif what == "age":
                    r = ask(rng.choice(["how old am i", "whats my age"]), "people")
                    tally.check("people: remembers the age", bool(r) and str(truth["age"]) in r.text, f"{name}: {truth['age']}", r and r.text)
                elif what == "study":
                    r = ask(rng.choice(["what am i studying", "what do i study", "whats my major"]), "people")
                    tally.check("people: remembers the studies", bool(r) and truth["study"] in r.text.lower(), f"{name}: {truth['study']}", r and r.text)
                elif what == "likes" and truth["likes"]:
                    r = ask("what do i like", "people")
                    tally.check("people: remembers likes", bool(r) and any(x in r.text.lower() for x in truth["likes"]), f"{name}: {truth['likes']}", r and r.text)
                    tally.check("people: forgets what you stopped liking", bool(r) and not any(x in r.text.lower() for x in truth.get("gone", ())),
                                f"{name}: stopped {truth.get('gone')}", r and r.text)
    # different words, same meaning
    for intents, phrases in MEANING:
        for phrase in phrases:
            for variant in (phrase, phrase + ".", phrase.upper(), phrase.capitalize() + "!", "hey " + phrase, phrase + " please" if not phrase.endswith("please") else phrase):
                fresh("Meaning")
                ask("hello", "meaning")
                r = ask(variant, "meaning")
                tally.check("meaning: same meaning", bool(r) and bool(set(r.intent.split(" + ")) & intents), f"{variant!r} should be {sorted(intents)[0]}", r and f"{r.intent}: {r.text}")
    # facts about herself
    for questions, must, never in HERSELF:
        for q in questions:
            for variant in (q, q + "?", "yo " + q, q + " fr"):
                fresh("Herself")
                r = ask(variant, "herself")
                ok = bool(r) and (not must or any(w in r.text.lower() for w in must)) and not any(re.search(n, r.text, re.IGNORECASE) for n in (never or ()))
                tally.check("herself: stays consistent", ok, variant, r and r.text)
    # one very long conversation
    fresh("Marathon")
    times = []
    for i in range(1500):
        t = time.perf_counter()
        r = ask(rng.choice(NOISE + [f"whats {i} plus 1", f"i love thing{i % 40}", f"my friend ali{i % 9} is nice"]), "marathon")
        times.append(time.perf_counter() - t)
        if r is not None and r.end_conversation:
            brain.start_session("Marathon")
    early, late = sorted(times[50:250])[100], sorted(times[-200:])[100]
    tally.check("marathon: doesn't slow down", late < max(early * 2, early + 0.08), f"typical reply {early * 1000:.0f} ms at the start, {late * 1000:.0f} ms after 1,500", "")
    tally.check("marathon: conversation memory stays small", len(brain.context.turns) <= 60, f"{len(brain.context.turns)} turns held", "")
    size = len(json.dumps(brain.user, ensure_ascii=False))
    tally.check("marathon: a person's file stays small", size < 60000, f"profile is {size / 1000:.0f} KB", "")
    json.dump({"groups": tally.groups, "failures": tally.failures}, open(box / "result.json", "w", encoding="utf-8"), ensure_ascii=False)
    sys.stdout.flush()
    os._exit(0)


# ---------- The real program with parts failing ----------
def breakdown(mode, scenario):
    box = Path(os.environ["CHAOS_BOX"])
    sys.path.insert(0, str(ROOT))
    sys.stdout.reconfigure(errors="replace")
    import config
    sandbox(config, box, mode)
    config.CAMERA_ENABLED = True
    if scenario == "broken_memory":
        (Path(config.MEMORY_FILE)).write_text('{"ali": {"name": "Ali", "facts": [1,2', encoding="utf-8")
    if scenario == "missing_models":
        nothing = box / "missing.file"
        config.GPT_FILE = config.READER_FILE = config.LEARNED_REPLIES_FILE = config.EMOTION_MODEL_FILE = config.ENCYCLOPEDIA_FILE = config.FULL_WIKIPEDIA_FILE = nothing
    import learner
    learner.Learner.retrain_in_background = lambda self: None
    import numpy as np
    import pygame
    import camera as cam_module
    import ears as ears_module

    def fake_start(self):
        self.ready = True
        crop = np.random.default_rng(1).integers(0, 255, (100, 100), dtype=np.uint8)
        picture = np.full((480, 640, 3), 40, dtype=np.uint8)

        def feed():
            while not self._stop:
                now = time.monotonic()
                self.frame = picture
                with self._lock:
                    self.box, self._crop, self.seen_at = (200, 120, 180, 180), crop, now
                    self.first_seen = self.first_seen or now
                self.faces = [(200, 120, 180, 180)]
                time.sleep(.06)
        threading.Thread(target=feed, daemon=True).start()
        return True
    cam_module.Camera.start = fake_start

    def fake_ears(self):
        self.ready, self.problem, self.model_name, self.device_name = True, None, "fake", "test"
    ears_module.Ears.__init__ = fake_ears
    ears_module.Ears.listen_held = lambda self, held: ("what is 2 plus 2", 2.0)
    ears_module.Ears.listen = lambda self, should_stop=None, give_up_after=None: ("what is 2 plus 2", 2.0)
    import main
    sys.stdin = None
    tally = Tally()
    said = []

    class FakeVoice:
        def __init__(self): pass
        def level(self): return 0.1
        def speak(self, text):
            if scenario == "voice_dies" and len(said) > 1:
                raise RuntimeError("the speaker was unplugged")
            if scenario == "close_mid_reply":
                time.sleep(0.25)

    class FakeSounds:
        ready = True
        def __init__(self, voice): pass
        def play(self, *a, **k):
            if scenario == "sounds_die":
                raise RuntimeError("sound card gone")
    main.Voice, main.Sounds = FakeVoice, FakeSounds
    real_say = main.say

    def say(text, reply=None):
        said.append(text)
        real_say(text, reply)
    main.say = say

    def send(text, wait=7):
        n = len(said)
        main.typed_in_window(text)
        end = time.monotonic() + wait
        while len(said) == n and time.monotonic() < end:
            time.sleep(.01)
        time.sleep(.1)
        return " ".join(said[n:])

    def until(test, seconds=10):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if test():
                return True
            time.sleep(.03)
        return False

    def shut():
        if config.EVENT_MODE:
            main._inbox.put(main.SHUTDOWN)
        else:
            main._inbox.put("quit")

    finished = threading.Event()

    def drive():
        face = main.face
        until(lambda: face.ready and not face.loading, 70)
        time.sleep(.6)
        send("hi im tester")
        if scenario == "mic_dies":
            def broken(*a, **k):
                raise OSError("microphone unplugged")
            main.ears.listen_held = main.ears.listen = broken
            for _ in range(3):
                if config.EVENT_MODE:
                    face._handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0, unicode=" "))
                    time.sleep(.15)
                    face._handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_SPACE, mod=0))
                else:
                    main._inbox.put("")
                time.sleep(.3)
        if scenario == "camera_dies":
            def broken(*a, **k):
                raise RuntimeError("camera unplugged")
            main.camera.sees_face = main.camera.recognize = main.camera.look = main.camera.preview = broken
            face.look = broken
            if config.EVENT_MODE:
                face.preview = broken
        if scenario == "window_glitch":
            real = face.draw
            count = [0]

            def bad(screen, now):
                count[0] += 1
                if count[0] < 12:
                    raise ValueError("one bad frame")
                real(screen, now)
            face.draw = bad
            time.sleep(.8)
        if scenario == "disk_full":
            import storage
            def full(*a, **k):
                raise OSError(28, "No space left on device")
            storage.save_json = full
            import memory as memory_module
            memory_module.save_json = full
            import learner as learner_module
            learner_module.save_json = full
            main.brain_for_test = None
            if config.CLASS_TEST:
                shutil.rmtree(config.CLASS_TEST_DIR, ignore_errors=True)
                (config.CLASS_TEST_DIR).write_text("in the way", encoding="utf-8")
        if scenario == "brain_crash":
            import brain as brain_module
            real = brain_module.Brain._decide
            hits = [0]

            def bomb(self, text):
                hits[0] += 1
                if hits[0] == 1:
                    raise KeyError("a bug in the brain")
                return real(self, text)
            brain_module.Brain._decide = bomb
            r = send("anything at all")
            tally.check("survives", bool(r), "she says something after a brain bug", r)
        if scenario == "flood":
            for i in range(150):
                main.typed_in_window(f"message number {i}")
            until(lambda: main._inbox.empty(), 45)
            settled = [-1]                        # (the last flood message may still be getting its reply)
            while settled[0] != len(said):
                settled[0] = len(said)
                time.sleep(1.0)
        if scenario == "key_mash":
            rng = random.Random(4)
            keys = [pygame.K_SPACE, pygame.K_RETURN, pygame.K_BACKSPACE, pygame.K_F11, pygame.K_a, pygame.K_v, pygame.K_TAB, pygame.K_UP]
            if config.EVENT_MODE:
                keys.append(pygame.K_ESCAPE)          # (in normal mode Esc is supposed to close her)
            for _ in range(600):
                k, mod = rng.choice(keys), rng.choice([0, 0, pygame.KMOD_SHIFT, pygame.KMOD_CTRL])
                try:
                    face._handle(pygame.event.Event(rng.choice([pygame.KEYDOWN, pygame.KEYUP]), key=k, mod=mod, unicode="a"))
                    if rng.random() < .3:
                        face._handle(pygame.event.Event(pygame.TEXTINPUT, text=rng.choice(["a", " ", "\n", "😂", "\x00", "ب"])))
                except Exception as error:
                    tally.check("survives", False, f"key {k} crashed the window", f"{type(error).__name__}: {error}")
                time.sleep(.002)
            face._handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_SPACE, mod=0))
            face.typing = ""
            time.sleep(1.5)
            until(lambda: main._inbox.empty(), 12)
            if config.EVENT_MODE:
                tally.check("survives", face.ready, "key mashing doesn't close her", "")
        if scenario == "close_mid_reply":
            main.typed_in_window("tell me a joke")
            time.sleep(.05)
            shut()
            finished.set()
            return
        if not face.ready and not config.EVENT_MODE:      # (F11, Esc in normal mode may legally close her)
            finished.set()
            return
        r = send("what is 2 plus 2", 12)
        if not r:
            r = send("what is 2 plus 2", 12)
        tally.check("survives", "4" in " ".join(said[-4:]), f"{scenario}: she still answers afterwards", said[-2:])
        finished.set()
        shut()

    threading.Thread(target=drive, daemon=True).start()

    class Null:
        def write(self, s): return len(s)
        def flush(self): pass
        def reconfigure(self, **k): pass
    keep, sys.stdout = sys.stdout, Null()
    crash = None
    try:
        main.run()
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as error:
        import traceback
        crash = f"{type(error).__name__}: {error} @ " + traceback.format_exc()[-420:]
    sys.stdout = keep
    tally.check("survives", crash is None, f"{scenario}: the program kept running", crash)
    tally.check("survives", finished.is_set(), f"{scenario}: the test reached the end", "")
    json.dump({"groups": tally.groups, "failures": tally.failures}, open(box / "result.json", "w", encoding="utf-8"), ensure_ascii=False)
    sys.stdout.flush()
    os._exit(0)


# ---------- The boss ----------
def fingerprint():
    out = {}
    for f in ("memory.json", "learned.json", "taught_knowledge.json", "unknown.txt", "errors.txt", "event_errors.txt"):
        p = ROOT / "data" / f
        out[f] = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    for folder in (ROOT / "data/chat_logs", ROOT / "faces"):
        out[folder.name] = sorted((str(p), p.stat().st_size) for p in folder.rglob("*") if p.is_file()) if folder.exists() else []
    return out


def run(mode, *args, limit=900):
    box = Path(tempfile.mkdtemp(prefix=f"chaos_{mode}_"))
    temp = box / "tmp"
    temp.mkdir()
    env = {**os.environ, "CHAOS_BOX": str(box), "SDL_VIDEODRIVER": "dummy", "TMP": str(temp), "TEMP": str(temp), "PYTHONIOENCODING": "utf-8"}
    env.pop("EIDITH_EVENT", None), env.pop("EIDITH_CLASS", None)
    if mode == "event":
        env["EIDITH_EVENT"] = "1"
    if mode == "class":
        env.update(EIDITH_CLASS="1", EIDITH_CLASS_DIR=str(box / "class"))
    error = ""
    try:
        done = subprocess.run([sys.executable, __file__, *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
        error = done.stderr[-500:]
    except subprocess.TimeoutExpired:
        error = f"FROZE: no result after {limit} s"
    try:
        result = json.load(open(box / "result.json", encoding="utf-8"))
    except OSError:
        result = {"groups": {"survives": (1, 1)}, "failures": [{"group": "survives", "what": f"{args[-1]} in {mode}: no result", "reply": error}]}
    shutil.rmtree(box, ignore_errors=True)
    return result


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--talk":
        return conversations(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[1] == "--break":
        return breakdown(sys.argv[2], sys.argv[3])
    sys.stdout.reconfigure(errors="replace")
    show = "--show" in sys.argv
    modes = [m for m in MODES if m in sys.argv] or list(MODES)
    only = [b for b in BREAKDOWNS if b in sys.argv]
    before, everything, total, bad = fingerprint(), {}, 0, 0
    for mode in modes:
        start = time.time()
        groups, failures = {}, []
        parts = [] if only or "--breaks" in sys.argv else [run(mode, "--talk", mode)]
        if "--talks" not in sys.argv:
            parts += [run(mode, "--break", mode, s, limit=170) for s in (only or BREAKDOWNS)]
        for part in parts:
            for g, (d, w) in part["groups"].items():
                a, b = groups.get(g, (0, 0))
                groups[g] = (a + d, b + w)
            failures += part["failures"]
        everything[mode] = failures
        print(f"\n===== {mode.upper()} ({time.time() - start:.0f} s) =====", flush=True)
        for g, (d, w) in sorted(groups.items()):
            total, bad = total + d, bad + w
            print(f"  {'OK  ' if not w else 'FAIL'} {g}: {d - w}/{d}")
        seen = {}
        for f in failures:
            seen[f["group"]] = seen.get(f["group"], 0) + 1
            if show or seen[f["group"]] <= 3:
                print(f"     [{f['group']}] {f['what']}\n         -> {f['reply']}")
    json.dump(everything, open(Path(tempfile.gettempdir()) / "eidith_chaos_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    same = before == fingerprint()
    print(f"\nTOTAL: {total - bad}/{total} passed. Real data untouched: {same}")
    sys.exit(0 if not bad and same else 1)


if __name__ == "__main__":
    main()
