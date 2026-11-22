"""
flow_test.py - can she keep up with how people really text?

    python tools/flow_test.py            # everything
    python tools/flow_test.py slang      # or: switch, several

Reads data/flow_tests.json and counts how often she gives up ("I don't know",
"Just checking...", "Gotcha, so what do you want to talk about?"):
- slang: "wsg", "no cap", "bruh whats 2+2", "im cooked"...
- switch: changing the subject WITHOUT saying so, from every kind of situation
  (in the middle of a riddle, a sad talk, an article...)
- several: a few questions in one message, with no numbers

It runs on a temporary copy of her memory, on the CPU, so it's safe while she's running.
Add every message that makes her fall back in real life to data/flow_tests.json.
"""
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never slows down a running Eidith
os.environ.pop("EIDITH_EVENT", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import config

GAVE_UP = ("fallback", "asking")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    tests = json.load(open(config.DATA_DIR / "flow_tests.json", encoding="utf-8"))
    temp = Path(tempfile.mkdtemp(prefix="eidith_flow_"))
    for name in ("MEMORY_FILE", "LEARNED_FILE", "TAUGHT_KNOWLEDGE_FILE", "UNKNOWN_LOG"):
        real = getattr(config, name)
        if real.exists():
            shutil.copy(real, temp / real.name)
        setattr(config, name, temp / real.name)
    config.CHAT_LOG_DIR = temp / "chat_logs"
    import learner
    learner.Learner.retrain_in_background = lambda self: None
    from brain import Brain
    from memory import Memory
    random.seed(7)
    brain = Brain(Memory(config.MEMORY_FILE))
    brain.can_see, brain.sees_face, brain.can_hear = True, (lambda: True), True
    totals = {}

    def attempt(group, setup, message):
        brain.start_session("Flowtester")
        brain.respond("hey")
        for line in setup:
            brain.respond(line)
        reply = brain.respond(message)
        left_game = not (setup and reply.source == "game")
        good = reply.source not in GAVE_UP and (group != "switch" or left_game)
        done, bad = totals.get(group, (0, 0))
        totals[group] = (done + 1, bad + (not good))
        if not good:
            where = f" [{setup[0]}]" if setup else ""
            print(f"  FELL BACK{where} {message!r} -> {reply.text[:80]}")
        brain.end_session()
        for person in list(brain.memory.people):
            if person not in ("dott",):
                brain.memory.people.pop(person, None)

    try:
        if which in ("all", "slang"):
            for message in tests["slang"]:
                attempt("slang", [], message)
        if which in ("all", "switch"):
            for setup in tests["setups"].values():
                for message in tests["topic_switches"]:
                    attempt("switch", setup, message)
        if which in ("all", "several"):
            for message in tests["several_at_once"]:
                attempt("several", [], message)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    print()
    for group, (done, bad) in totals.items():
        print(f"{group}: {done - bad}/{done} handled")


if __name__ == "__main__":
    main()
