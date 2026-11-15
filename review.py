"""
review.py - you teach Eidith, using the sentences she didn't understand.

Run it while Eidith is NOT running:
    python review.py            go through data/unknown.txt
    python review.py --learned  check what people taught her (delete bad lessons)

For each sentence in unknown.txt you see Eidith's top 3 guesses and pick:
    1 / 2 / 3   it belongs to that intent
    i           type the intent name yourself
    t           it's a trivia question: type the answer
    s           skip for now (stays in unknown.txt)
    d           delete it (junk)
    q           save and quit
At the end, the model is retrained with what you taught.
"""
import sys

import joblib

import config
import train
from knowledge import KnowledgeBase
from storage import load_json, save_json


def ask(prompt):
    return input(prompt).strip()


def review_unknown():
    if not config.UNKNOWN_LOG.exists():
        print("unknown.txt is empty. Nothing to review!")
        return

    model = joblib.load(config.MODEL_FILE)
    tags = sorted(intent["tag"] for intent in train.load_intents()["intents"])
    learned = load_json(config.LEARNED_FILE, [])
    knowledge = KnowledgeBase(config.KNOWLEDGE_FILE, config.TAUGHT_KNOWLEDGE_FILE)
    already_learned = {e["text"].lower() for e in learned}

    # Each line: date <tab> confidence <tab> guess <tab> sentence
    lines = config.UNKNOWN_LOG.read_text(encoding="utf-8").splitlines()
    texts = []
    for line in lines:
        text = line.split("\t")[-1]
        if text.lower() not in already_learned and text not in texts:
            texts.append(text)

    print(f"{len(texts)} sentences to review. (1/2/3, i, t, s, d, q)\n")
    done, new_examples = set(), 0
    for number, text in enumerate(texts, 1):
        probabilities = model.predict_proba([text])[0]
        top3 = probabilities.argsort()[::-1][:3]
        print(f'[{number}/{len(texts)}]  "{text}"')
        for i, index in enumerate(top3, 1):
            print(f"   {i}) {model.classes_[index]:16s} {probabilities[index]:.2f}")

        choice = ask("   > ").lower()
        tag = None
        if choice in ("1", "2", "3"):
            tag = model.classes_[top3[int(choice) - 1]]
        elif choice == "i":
            print("   intents:", ", ".join(tags))
            tag = ask("   intent name: ")
            if tag not in tags:
                print("   unknown intent, skipped")
                continue
        elif choice == "t":
            answer = ask("   answer: ")
            if answer:
                knowledge.add_fact(text, answer, taught_by=None)   # None = checked by you
                done.add(text)
                print("   saved as trivia")
            continue
        elif choice == "d":
            done.add(text)
            continue
        elif choice == "q":
            break
        else:
            continue   # skip

        learned.append({"text": text, "tag": tag, "taught_by": "review", "date": "review"})
        done.add(text)
        new_examples += 1
        print(f"   learned as {tag}")

    # Keep only the lines we didn't handle (and drop ones learned in conversation)
    remaining = [line for line in lines
                 if line.split("\t")[-1] not in done
                 and line.split("\t")[-1].lower() not in already_learned]
    config.UNKNOWN_LOG.write_text("\n".join(remaining) + ("\n" if remaining else ""), encoding="utf-8")
    save_json(config.LEARNED_FILE, learned)

    if new_examples:
        print(f"\nRetraining with {new_examples} new examples...")
        train.train_final_model()
        print("Done! Eidith knows them now.")


def review_learned():
    """Go through what people taught Eidith, and delete anything bad."""
    learned = load_json(config.LEARNED_FILE, [])
    taught = load_json(config.TAUGHT_KNOWLEDGE_FILE, [])
    print("Press Enter to keep, d to delete, q to stop.\n")

    kept, removed, stopped = [], 0, False
    for example in learned:
        if not stopped:
            choice = ask(f'"{example["text"]}" -> {example["tag"]}  (by {example["taught_by"]})  ').lower()
            stopped = choice == "q"
            if choice == "d":
                removed += 1
                continue
        kept.append(example)

    kept_facts = []
    for fact in taught:
        if not stopped:
            choice = ask(f'Q: {fact["questions"][0]}  A: {fact["answer"]}  (by {fact["taught_by"]})  ').lower()
            stopped = choice == "q"
            if choice == "d":
                removed += 1
                continue
        kept_facts.append(fact)

    save_json(config.LEARNED_FILE, kept)
    save_json(config.TAUGHT_KNOWLEDGE_FILE, kept_facts)
    print(f"\nRemoved {removed} lessons.")
    if removed:
        print("Retraining...")
        train.train_final_model()
        print("Done!")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")   # never crash on emoji the console can't show
    if "--learned" in sys.argv:
        review_learned()
    else:
        review_unknown()
