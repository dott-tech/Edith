"""
import_clinc.py - turn the CLINC150 dataset into training data for Eidith.

    python tools/import_clinc.py

CLINC150 (Larson et al., 2019, CC BY 3.0) has 23,700 sentences people typed
to a voice assistant, labeled with 150 intents, plus "out of scope" sentences
that don't fit any intent.

What we take:
1. MATCHING intents: 19 CLINC intents mean the same as one of Eidith's
   (tell_joke -> joke, how_old_are_you -> age...). We take PER_INTENT
   sentences from each, so they don't outweigh Eidith's own intents.
2. OUT OF SCOPE: CLINC's out-of-scope sentences, plus a few from each CLINC
   intent Eidith doesn't do (banking, flights, car repair...). These train
   Eidith's "out_of_scope" intent, so she learns what "not my topic" looks like.
3. A TEST SET of out-of-scope sentences that is never used for training,
   so train.py can honestly measure how often off-topic messages fool her.

Output: data/clinc_examples.json (train.py reads it automatically).
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from storage import save_json

SOURCE = config.DATA_DIR / "external" / "clinc150" / "data_full.json"
PER_INTENT = 50            # sentences per matching intent
OUT_OF_SCOPE_OWN = 100     # CLINC's own out-of-scope sentences for training
PER_OTHER_INTENT = 1       # sentences from each CLINC intent Eidith doesn't do
OFF_TOPIC_TEST = 300       # held-out out-of-scope sentences for train.py's check

# CLINC intent -> Eidith intent
MAPPING = {
    "greeting": "greeting", "goodbye": "goodbye", "thank_you": "thanks", "yes": "yes", "no": "no",
    "tell_joke": "joke", "fun_fact": "fun_fact", "time": "time_date", "date": "time_date",
    "weather": "weather", "what_is_your_name": "who_are_you", "are_you_a_bot": "who_are_you",
    "who_made_you": "creator", "where_are_you_from": "creator", "how_old_are_you": "age",
    "what_are_your_hobbies": "robot_hobbies", "user_name": "ask_my_name",
    "what_can_i_ask_you": "help", "meal_suggestion": "food", "play_music": "music",
}
# CLINC intents that are close to something Eidith does, so they'd be
# confusing as "out of scope" examples: we skip them entirely
SKIP = {"maybe", "repeat", "change_ai_name", "change_user_name", "do_you_have_pets", "meaning_of_life",
        "who_do_you_work_for", "next_song", "what_song", "update_playlist", "change_volume", "whisper_mode",
        "change_speed", "change_accent", "change_language", "cancel", "how_busy", "next_holiday", "definition",
        "spelling", "calculator", "flip_coin", "roll_dice", "recipe", "cook_time", "calories", "nutrition_info",
        "ingredients_list", "ingredient_substitution", "food_last", "restaurant_suggestion"}


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Missing {SOURCE}. Run: python tools/download_datasets.py")
    raw = json.loads(SOURCE.read_text(encoding="utf-8"))
    rng = random.Random(config.RANDOM_SEED)

    by_intent = {}   # every CLINC sentence (train + val + test), grouped by intent
    for split in ("train", "val", "test"):
        for text, intent in raw[split]:
            by_intent.setdefault(intent, []).append(text.lower())

    examples = []
    # 1. Matching intents (two CLINC intents can share one Eidith intent: split the budget)
    targets = {}
    for clinc, eidith in MAPPING.items():
        targets.setdefault(eidith, []).append(clinc)
    for eidith, sources in targets.items():
        share = PER_INTENT // len(sources)
        for clinc in sources:
            for text in rng.sample(by_intent[clinc], share):
                examples.append({"text": text, "tag": eidith})

    # 2. Out of scope: CLINC's own + a few from intents Eidith doesn't do
    own = [t for t, _ in raw["oos_train"]] + [t for t, _ in raw["oos_val"]]
    for text in rng.sample(own, OUT_OF_SCOPE_OWN):
        examples.append({"text": text.lower(), "tag": "out_of_scope"})
    others = [i for i in by_intent if i not in MAPPING and i not in SKIP]
    for clinc in sorted(others):
        for text in rng.sample(by_intent[clinc], PER_OTHER_INTENT):
            examples.append({"text": text, "tag": "out_of_scope"})

    # 3. Held-out test set (never trained on)
    test = rng.sample([t.lower() for t, _ in raw["oos_test"]], OFF_TOPIC_TEST)

    save_json(config.CLINC_FILE, {
        "source": "CLINC150 (Larson et al., EMNLP 2019), CC BY 3.0, github.com/clinc/oos-eval",
        "examples": examples,
        "off_topic_test": test,
    })
    counts = {}
    for e in examples:
        counts[e["tag"]] = counts.get(e["tag"], 0) + 1
    print(f"Saved {len(examples)} training sentences + {len(test)} test sentences to {config.CLINC_FILE}")
    print(", ".join(f"{tag}: {n}" for tag, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
