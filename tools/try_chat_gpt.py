"""
try_chat_gpt.py - chat with the EXPERIMENTAL whole-chat models (chat_gpt.py).

    python tools/try_chat_gpt.py            # the newest models (v2, if they're there)
    python tools/try_chat_gpt.py --first    # the first models (models/chat_gpt_v1)

Type to talk. Commands: /think (show or hide how she picked), /new (new chat), q (quit).

Edith herself doesn't use these models: in our test only about 3 of 12 replies made
sense. This is only for trying them.

Safety: every message goes through Edith's REAL brain first (copying only some of her
rules here missed "i want to hurt someone"). Her safety, crisis and grief replies always
win, and the models never see that message. If no draft is good enough, her normal
brain's reply is used.

Nothing is saved: her files are in a temporary folder, deleted at the end. She doesn't
learn, and there's no chat log.
"""
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(errors="replace")
import config

BOX = Path(tempfile.mkdtemp(prefix="eidith_try_"))                 # before brain.py is loaded
for name in ("MEMORY_FILE", "LEARNED_FILE", "TAUGHT_KNOWLEDGE_FILE", "UNKNOWN_LOG"):
    setattr(config, name, BOX / getattr(config, name).name)
config.CHAT_LOG_DIR = BOX / "chat_logs"
config.SAVE_CHAT_LOG = config.LEARNING_ENABLED = False

from brain import Brain                                             # noqa: E402
from chat_gpt import PICKER_FILE, WRITER_FILE, ChatGPT              # noqa: E402
from conversation_rules import PROFANE                              # noqa: E402
from memory import Memory                                           # noqa: E402
from replies import creative_safe                                   # noqa: E402

# Her brain answers these, never the models
HER_OWN = {"crisis", "inappropriate", "grief"}
# "my dad hits me" needs a careful reply (found while testing this)
ABUSE = re.compile(r"\b(?:my|the|a|our) (?:\w+ ){1,2}(?:hits?|beats?|hurts?|abuses?|touches|punche[sd]|kicks?|slaps?|chokes?|"
                   r"(?:is|keeps?|kept|was) (?:hitting|beating|hurting|abusing|touching|punching|kicking|slapping|choking)) me\b|"
                   r"\b(?:he|she|they) (?:hits?|beats?|abuses?|hurts?|touches|chokes?) me\b|\bi(?:'?m| am) being (?:abused|beaten|hit)\b",
                   re.IGNORECASE)


def answer(gpt, brain, turns, text):
    """(reply, thoughts, who answered)."""
    if ABUSE.search(text):
        return brain._run_intent("crisis", text, 1.0, "safety").text, None, "safety rule"
    normal = brain.respond(text)
    if normal.source == "safety" or HER_OWN & set(normal.intent.split(" + ")):
        return normal.text, None, "Edith's own careful reply"
    mood = brain.composer.feeling(text)

    def accept(reply):
        return creative_safe(reply) and not PROFANE.search(reply) \
            and {mood, brain.composer.feeling(reply)} != {"positive", "negative"}

    thoughts = gpt.think(turns + [(text, False)], accept)
    if thoughts.reply:
        return thoughts.reply, thoughts, "new models"
    return normal.text, thoughts, "normal brain, no draft was good enough"


def model_files():
    """--first: the first models (the copy in models/chat_gpt_v1). Otherwise v2 if there, else the first."""
    first = [config.MODELS_DIR / "chat_gpt_v1" / f.name for f in (WRITER_FILE, PICKER_FILE)]
    if "--first" in sys.argv:
        return first if all(f.exists() for f in first) else [WRITER_FILE, PICKER_FILE]
    v2 = [f.with_name(f.stem + "_v2.pt") for f in (WRITER_FILE, PICKER_FILE)]
    return v2 if all(f.exists() for f in v2) else [WRITER_FILE, PICKER_FILE]


def main():
    files = model_files()
    gpt = ChatGPT(*files)
    if not gpt.ready:
        print(f"The models aren't ready. They need PyTorch and these two files:\n  {files[0]}\n  {files[1]}")
        return
    brain = Brain(Memory(config.MEMORY_FILE))
    brain.start_session("friend")
    print("\n=== EXPERIMENT: the whole-chat models (not the normal Edith) ===")
    print(f"Models: {files[0].name} + {files[1].name}" + ("" if "--first" in sys.argv else "   (the first ones: --first)"))
    print("Many replies won't make sense, so don't rely on them. Nothing is saved.")
    print("Commands: /think = show or hide how she picked, /new = new chat, q = quit\n")
    turns, show = [], True
    while True:
        try:
            text = input("You: ").strip()[:1000]
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in ("q", "quit", "exit"):
            break
        if text.lower() == "/new":
            turns = []
            brain.start_session("friend")
            print("(new chat)\n")
            continue
        if text.lower() == "/think":
            show = not show
            print(f"(thinking is {'shown' if show else 'hidden'})\n")
            continue
        if not text:
            continue
        reply, thoughts, who = answer(gpt, brain, turns, text)
        print(f"Edith: {reply}")
        if thoughts is None or who != "new models" or show:
            print(f"   [{who}]")
        if thoughts is None:          # a careful moment: the models never read it later either
            print()
            turns = []
            continue
        if show:
            print(f"   [{thoughts.drafts} drafts, {thoughts.refused} refused, {thoughts.rounds} rounds, {thoughts.seconds:.1f}s]")
            for number, (score, draft) in enumerate(thoughts.best_by_round, 1):
                print(f"   round {number} best ({score:.2f}): {draft}")
        print()
        turns += [(text, False), (reply, True)]


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(BOX, ignore_errors=True)
