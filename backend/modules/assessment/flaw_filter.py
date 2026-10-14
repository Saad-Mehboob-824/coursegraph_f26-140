"""Automated flaw filter. Start with cheap structural checks; add the 19-flaw rubric
items one function at a time so each can be tested on its own."""
from contracts import Question


def flaw_check(q: Question) -> list[str]:
    flaws = []
    if not 0 <= q.answer_index < len(q.options):
        flaws.append("answer index outside the options")
    if len({o.strip().lower() for o in q.options}) < len(q.options):
        flaws.append("duplicate options")
    if any(o.strip().lower() in ("all of the above", "none of the above") for o in q.options):
        flaws.append("all/none of the above")
    if len(q.options) < 3:
        flaws.append("fewer than three options")
    if q.options and max(len(o) for o in q.options) > 2.5 * (sum(len(o) for o in q.options) / len(q.options)):
        flaws.append("one option much longer than the rest")
    return flaws
