"""Learner reports suspend a question until someone reviews it."""
from contracts import Question


def report(q: Question, reason: str) -> Question:
    return q.model_copy(update={"status": "suspended"})
