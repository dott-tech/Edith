"""
knowledge_test.py - how many questions about the world does Edith answer RIGHT?

Every question is asked in its own chat (data/knowledge_test.json). Three results:
  right    the reply contains the answer
  honest   she says she doesn't know (or asks to be taught): not great, but not false
  wrong    anything else: a sentence that doesn't answer the question is the worst one,
           because it sounds like an answer

"dev" questions are for improving her. "holdout" questions only measure: their
failures aren't printed, so nobody can fix them one by one (that would make the
score look better without making her better).

    python tools/knowledge_test.py          # both scores, and the dev failures
    python tools/knowledge_test.py -v       # also every dev reply

Safe: uses conversation_test.py's throwaway copies of her data files.
"""
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversation_test import SANDBOX, Brain, Memory, config      # noqa: E402  (sets up the throwaway files)

HONEST = re.compile(r"\b(?:don't know|doesn't (?:say|answer|name)|not in my brain|teach me|not sure|no idea|beyond my skills|"
                    r"can't help with that|didn't (?:quite )?get|a little lost|went over my head|another way)\b", re.IGNORECASE)


def main():
    tests = json.load(open(config.DATA_DIR / "knowledge_test.json", encoding="utf-8"))
    random.seed(7)
    brain = Brain(Memory(config.MEMORY_FILE))
    for part in ("dev", "holdout"):
        results, words = Counter(), []
        for question, answer in tests[part]:
            brain.start_session("Tester")
            reply = brain.respond(question)
            brain.end_session()
            result = ("right" if re.search(answer, reply.text, re.IGNORECASE)
                      else "honest" if HONEST.search(reply.text) else "wrong")
            results[result] += 1
            words.append(len(reply.text.split()))
            if part == "dev" and (result != "right" or "-v" in sys.argv):
                print(f"  {result:6} {question}\n         {reply.text}   [{reply.intent} {reply.source}]")
        print(f"{part}: {results['right']}/{len(tests[part])} right, {results['honest']} honest, {results['wrong']} wrong "
              f"({sum(words) / len(words):.0f} words per answer, longest {max(words)})")
    shutil.rmtree(SANDBOX, ignore_errors=True)


if __name__ == "__main__":
    main()
