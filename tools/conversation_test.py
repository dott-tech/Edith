"""
conversation_test.py - test Edith on WHOLE conversations, not single sentences.

data/conversation_tests.json has real and realistic chats. For every turn it says
what a good reply must do ("has" one of these), must not do ("not"), which intent
fits, or that the chat should end. One sentence alone can't test "she remembers
my exam went badly"; a conversation can.

Safe: all of Edith's data files point to a temporary folder (a copy), so
memory.json, learned.json etc. are never changed, and she never retrains.

    python tools/conversation_test.py            # all conversations, show the failures
    python tools/conversation_test.py -v         # also show every reply
    python tools/conversation_test.py exam       # only conversations with "exam" in the name
"""
import json
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import config

SANDBOX = Path(tempfile.mkdtemp(prefix="eidith_convtest_"))
for name in ("MEMORY_FILE", "LEARNED_FILE", "TAUGHT_KNOWLEDGE_FILE", "UNKNOWN_LOG"):
    real = getattr(config, name)
    if real.exists():
        shutil.copy(real, SANDBOX / real.name)
    setattr(config, name, SANDBOX / real.name)
config.CHAT_LOG_DIR = SANDBOX / "chat_logs"                       # never the real chat logs

import learner                                                     # noqa: E402
learner.Learner.retrain_in_background = lambda self: None          # never retrain in a test
from brain import Brain                                            # noqa: E402
from memory import Memory                                          # noqa: E402


def check(turn, reply):
    """Return the list of problems with this reply (empty = good)."""
    problems = []
    text = reply.text
    if turn.get("has") and not any(re.search(p, text, re.IGNORECASE) for p in turn["has"]):
        problems.append(f"should contain one of {turn['has']}")
    for pattern in turn.get("not", []):
        if re.search(pattern, text, re.IGNORECASE):
            problems.append(f"should NOT contain {pattern!r}")
    if turn.get("intent") and reply.intent not in turn["intent"]:
        problems.append(f"intent should be {turn['intent']}, was {reply.intent}")
    if turn.get("ends") and not reply.end_conversation:
        problems.append("should end the conversation")
    return problems


def main():
    verbose = "-v" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    tests = json.load(open(config.DATA_DIR / "conversation_tests.json", encoding="utf-8"))["conversations"]
    private = config.DATA_DIR / "private_conversation_tests.json"      # real chats: kept on this laptop only
    if private.exists():
        tests += json.load(open(private, encoding="utf-8"))["conversations"]
    random.seed(7)
    brain = Brain(Memory(config.MEMORY_FILE))
    passed = total = 0
    for conversation in tests:
        if only and not any(o.lower() in conversation["name"].lower() for o in only):
            continue
        turns = conversation["turns"]
        name = brain.extract_name(turns[0]["say"], allow_bare=True) or "Tester"
        opening = brain.start_session(name)
        lines = [f"  (start: {turns[0]['say']!r} -> {opening})"]
        failed = 0
        for turn in turns[1:]:
            reply = brain.respond(turn["say"])
            checks = sum(1 for key in ("has", "not", "intent", "ends") if turn.get(key))
            problems = check(turn, reply)
            total += checks
            passed += checks - min(checks, len(problems))
            if problems or verbose:
                mark = "FAIL" if problems else "ok  "
                lines.append(f"  {mark} > {turn['say']}\n         {reply.text}   [{reply.intent} {reply.source}]")
                lines += [f"         - {p}" for p in problems]
            failed += bool(problems)
            if reply.end_conversation:
                break
        brain.end_session()
        print(f"{'OK  ' if not failed else 'FAIL'} {conversation['name']}")
        if failed or verbose:
            print("\n".join(lines))
    print(f"\nChecks passed: {passed}/{total} ({passed / max(total, 1):.0%})")
    shutil.rmtree(SANDBOX, ignore_errors=True)


if __name__ == "__main__":
    main()
