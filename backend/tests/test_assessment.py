from contracts import Question
from modules.assessment import flaw_check, report


def q(options, answer=0):
    return Question(id="q", concept_ids=["array"], stem="?", options=options, answer_index=answer)


def test_clean_question_passes():
    assert flaw_check(q(["O(1)", "O(n)", "O(log n)", "O(n^2)"])) == []


def test_flaws_are_caught():
    assert "duplicate options" in flaw_check(q(["a", "a", "b"]))
    assert "all/none of the above" in flaw_check(q(["x", "y", "All of the above"]))


def test_report_suspends():
    assert report(q(["a", "b", "c"]), "wrong key").status == "suspended"
