"""
event_face_test.py - event mode: does she still know you when you talk to her AGAIN?

    python tools/event_face_test.py

A real test found this: she recognized a face, the chat ended, the same person stayed
there and talked again, and she asked their name and called them "Friend". She only
checked faces when someone ARRIVED in front of the camera, not when someone talked.

Uses the real main.py with a fake camera, voice and keyboard (no mic, no webcam, no
sound), in event mode, so everything is in a temporary folder that's deleted at the end.
"""
import os
import sys
import time
from pathlib import Path

os.environ["EIDITH_EVENT"] = "1"
os.environ.pop("EIDITH_CLASS", None)
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(os.environ.get("EDITH_FOLDER") or Path(__file__).resolve().parent.parent)))
sys.stdout.reconfigure(errors="replace")
import config

config.VOICE_ENABLED = config.SOUNDS = config.LISTENING_ENABLED = config.CAMERA_ENABLED = False
import main
from brain import Brain
from memory import Memory

brain = Brain(Memory(config.MEMORY_FILE))
main.brain_lines = brain.say_line
main.feeling = brain.composer.feeling
said, answers = [], []
main.say = lambda text, reply=None: said.append(text)
main.listen = lambda timeout=None: answers.pop(0) if answers else main.SHUTDOWN


def scene(sees, name=None, distance=None, guests=("Sara",), replies=()):
    """What the camera sees, who it thinks it is, and what the person answers."""
    camera = main.camera
    camera.ready = True
    camera.guests = {g.lower(): {"name": g, "at": time.monotonic()} for g in guests}
    camera.sees_face = lambda for_seconds=0.0: sees
    camera.recognize = lambda seconds=1.5: (name, distance)
    camera.knows = lambda key: False
    main._event_face, main._recognized = None, False
    said.clear()
    answers[:] = list(replies)


SURE, UNSURE, STRANGER = config.EVENT_FACE_SURE - 5, config.EVENT_FACE_ASK - 3, config.EVENT_FACE_ASK + 10
ASKED = lambda: any(line in said for line in
                    [l.replace("{robot}", config.ROBOT_NAME) for l in brain.lines["ask_name"]])
results = []


def check(label, ok, extra=""):
    results.append(ok)
    print(f"  {'OK  ' if ok else 'FAIL'} {label}{'' if ok else f'   {extra} said={said}'}")


# 1. The real case: still standing there, and they just start talking
scene(True, "sara", SURE, replies=["what"])
who = main.identify_user(brain, "hi")
check("talks again without stepping away: known by name", who[0] == "Sara" and not ASKED(), who)
check("...and greeted as someone she recognized", main._recognized == "sure", main._recognized)

# 2. The question they woke her with is still answered
scene(True, "sara", SURE, replies=["what"])
who = main.identify_user(brain, "what is the capital of france")
check("their question isn't lost", who[0] == "Sara" and who[1] == "what is the capital of france", who)

# 3. Not sure: she asks, and only a yes counts
scene(True, "sara", UNSURE, replies=["yes"])
who = main.identify_user(brain, "hi")
check("not sure: asks 'is that you?', yes = known", who[0] == "Sara" and not ASKED(), who)
scene(True, "sara", UNSURE, replies=["no", "my name is Ali"])
who = main.identify_user(brain, "hi")
check("not sure, 'no': asks the name", who[0] == "Ali" and ASKED(), who)
scene(True, "sara", UNSURE, replies=["no im Ali"])
who = main.identify_user(brain, "hi")
check("not sure, 'no im Ali': Ali, without asking again", who[0] == "Ali" and not ASKED(), who)

# 4. Never the last visitor's name for somebody else
scene(True, "sara", STRANGER, replies=["my name is Omar"])
who = main.identify_user(brain, "hi")
check("a different face is never called Sara", who[0] == "Omar" and main._recognized is False, who)
scene(False, "sara", SURE, replies=["my name is Omar"])
who = main.identify_user(brain, "hi")
check("no face in view: asks the name", who[0] == "Omar" and ASKED(), who)
scene(True, None, None, guests=(), replies=["my name is Omar"])
who = main.identify_user(brain, "hi")
check("nobody saved: asks the name", who[0] == "Omar" and ASKED(), who)

# 5. A name they say wins over the camera
scene(True, "sara", SURE)
who = main.identify_user(brain, "hi im Omar")
check("a name they say wins over the camera", who[0] == "Omar", who)

# 6. The presenter: only when she's sure (a stranger is never called her creator)
scene(True, config.EVENT_PRESENTER, SURE, guests=(), replies=["what"])
who = main.identify_user(brain, "hi")
check("the presenter talks again: known", who[0].lower() == config.EVENT_PRESENTER and main._recognized == "presenter", who)
scene(True, config.EVENT_PRESENTER, UNSURE, guests=(), replies=["my name is Omar"])
who = main.identify_user(brain, "hi")
check("looks a bit like the presenter: asks the name", who[0] == "Omar" and main._recognized is False, who)

# 7. She asked the name because no face was in view; now it is, and the answer isn't a name
scene(False, "sara", SURE, replies=["what is the capital of france"])
real_listen = main.listen


def steps_in(timeout=None):
    main.camera.sees_face = lambda for_seconds=0.0: True
    return real_listen(timeout)


main.listen = steps_in
who = main.identify_user(brain, "hi")
main.listen = real_listen
check("the face shows up after she asks: Sara, not Friend", who[0] == "Sara", who)

# 8. A prank name in her guest list never gets through the new way either
check("a stranger who won't say a name is still Friend",
      (scene(True, None, None, guests=(), replies=["what is the capital of france"]),
       main.identify_user(brain, "hi"))[1][0] == "Friend")

print(f"\n{sum(results)}/{len(results)} passed")
import shutil                                                       # noqa: E402
config.EVENT_LOCK.close()
shutil.rmtree(config.EVENT_DIR, ignore_errors=True)
sys.stdout.flush()
os._exit(0 if all(results) else 1)
