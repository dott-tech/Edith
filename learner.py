"""
learner.py - lets Eidith learn new sentences while she's talking.

When someone confirms what they meant ("I'm heading home" -> yes, I'm
saying goodbye), the sentence is:
1. saved right away to data/learned.json (so it survives a restart), then
2. used to retrain the model in a BACKGROUND THREAD, so Eidith can keep
   talking while she learns. When training finishes, the brain switches
   to the new model.

This is "active learning": the model asks a human about the examples it's
least sure of, and only learns from answers a human confirmed.
"""
import threading
from datetime import date

import config
import train
from storage import load_json, save_json


class Learner:
    def __init__(self, on_new_model):
        """on_new_model(model) is called whenever a freshly trained model is ready."""
        self.on_new_model = on_new_model
        self.examples = load_json(config.LEARNED_FILE, [])
        self._lock = threading.Lock()
        self._busy = False          # a training thread is running
        self._run_again = False     # something new was learned while training

        # If the program was closed before the last retrain finished,
        # learned.json is newer than the model: catch up now.
        if self._model_is_outdated():
            self.retrain_in_background()

    def can_teach(self, user):
        if not config.LEARNING_ENABLED or user is None:
            return False
        teachers = [t.lower() for t in config.TEACHERS]
        return not teachers or user["name"].lower() in teachers

    def learn_example(self, text, tag, user):
        """Remember that `text` means `tag`, then retrain in the background.
        (Correcting a lesson replaces it: "i like the vibe" can't mean two things.)"""
        if any(e["text"].lower() == text.lower() and e["tag"] == tag for e in self.examples):
            return
        self.examples = [e for e in self.examples if e["text"].lower() != text.lower()]
        self.examples.append({
            "text": text,
            "tag": tag,
            "taught_by": user["name"],
            "date": date.today().isoformat(),
        })
        save_json(config.LEARNED_FILE, self.examples)
        self.retrain_in_background()

    def unlearn(self, text):
        """Forget a lesson ("no, that's wrong" right after she learned it)."""
        before = len(self.examples)
        self.examples = [e for e in self.examples if e["text"].lower() != text.lower()]
        if len(self.examples) != before:
            save_json(config.LEARNED_FILE, self.examples)
            self.retrain_in_background()
        return len(self.examples) != before

    def retrain_in_background(self):
        if not config.LEARNING_ENABLED:  # event mode: her brain stays exactly as it is
            return
        with self._lock:
            if self._busy:              # already training: just train once more after
                self._run_again = True
                return
            self._busy = True
        # daemon=True: if you quit mid-training, the program still closes.
        threading.Thread(target=self._training_loop, daemon=True).start()

    def _training_loop(self):
        while True:
            try:
                model = train.train_final_model()
                self.on_new_model(model)
            except Exception as error:   # never let a training problem crash the robot
                print(f"\n[learner] retraining failed: {error}")
            with self._lock:
                if not self._run_again:
                    self._busy = False
                    return
                self._run_again = False

    def _model_is_outdated(self):
        learned, model = config.LEARNED_FILE, config.MODEL_FILE
        return learned.exists() and model.exists() and \
            learned.stat().st_mtime > model.stat().st_mtime
