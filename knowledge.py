"""
knowledge.py - Eidith's trivia knowledge, like a tiny search engine.

Two sources of facts:
- data/knowledge.json: built-in facts you wrote
- data/taught_knowledge.json: facts people taught Eidith while talking
  (each one remembers who taught it, because Eidith can't check if it's true)

When you ask something, we find the stored question that looks most like
yours and return its answer, but only if it's similar enough.

How "similar" is measured:
- Both sentences become TF-IDF vectors (lists of numbers), once by words
  and once by character chunks.
- Cosine similarity compares two vectors: 1.0 = identical, 0.0 = nothing
  in common.
- The final score is the average of the word score and the character score.
"""
from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from storage import load_json, save_json

# Small words that appear in almost every question, so they say nothing
# about WHICH question it is. "capital of france" vs "capital of iraq"
# should differ by "france" / "iraq", not match because of "what is the".
FILLER_WORDS = ["else", "what", "is", "the", "a", "an", "of", "are", "do", "does", "you", "know",
                "tell", "me", "about", "in", "can", "please", "eidith", "how", "who", "s"]


class KnowledgeBase:
    def __init__(self, path, taught_path):
        self.taught_path = taught_path
        self.built_in = load_json(path, [])
        self.taught = load_json(taught_path, [])
        self._build_index()

    def _build_index(self):
        """Flatten every question phrasing and turn them all into vectors."""
        self.questions, self.answers, self.teachers = [], [], []
        # replies people taught her ("when I say whats up, say not much"): said as her own words
        self.replies = {entry["answer"] for entry in self.taught if entry.get("kind") == "reply"}
        for entry in self.built_in + self.taught:
            for question in entry["questions"]:
                self.questions.append(question)
                self.answers.append(entry["answer"])
                self.teachers.append(entry.get("taught_by"))

        self.words = TfidfVectorizer(analyzer="word", stop_words=FILLER_WORDS)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_vectors = self.words.fit_transform(self.questions)
        self.char_vectors = self.chars.fit_transform(self.questions)

    def search(self, text):
        """Find the stored question most like `text`.
        Returns (answer, score, taught_by, new_words):
        - taught_by is None for built-in facts
        - new_words lists words that appear in NO stored question. If there are
          any, the question is probably about something Eidith doesn't know
          ("tallest building" looks a lot like "tallest animal"!), so the
          brain only trusts a near-exact match."""
        word_scores = cosine_similarity(self.words.transform([text]), self.word_vectors)[0]
        char_scores = cosine_similarity(self.chars.transform([text]), self.char_vectors)[0]
        scores = (word_scores + char_scores) / 2
        best = scores.argmax()
        words = self.words.build_analyzer()(text)       # lowercase words minus filler words
        new_words = [w for w in words if w not in self.words.vocabulary_]
        return self.answers[best], float(scores[best]), self.teachers[best], new_words

    def is_reply(self, answer):
        return answer in self.replies

    def forget(self, question):
        """Remove a taught fact ("no, I'm not talking about that" right after teaching it)."""
        question = question.lower().strip(" ?!.")
        before = len(self.taught)
        self.taught = [fact for fact in self.taught if question not in fact["questions"]]
        if len(self.taught) != before:
            save_json(self.taught_path, self.taught)
            self._build_index()
        return len(self.taught) != before

    def add_fact(self, question, answer, taught_by, kind="fact"):
        """Learn a new fact (or a reply: kind="reply"), save it, and rebuild the search
        index (takes milliseconds). Teaching the same question again replaces the old answer."""
        question = question.lower().strip(" ?!.")
        self.taught = [fact for fact in self.taught if question not in fact["questions"]]
        entry = {
            "questions": [question],
            "answer": answer,
            "taught_by": taught_by,
            "date": date.today().isoformat(),
        }
        if kind != "fact":
            entry["kind"] = kind
        self.taught.append(entry)
        save_json(self.taught_path, self.taught)
        self._build_index()
