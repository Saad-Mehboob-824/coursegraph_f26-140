"""B. Assessment Engine (owner: M2).

Public interface:
    draft_questions(graph, concept_id) -> list[Question]      (TODO: LLM on the GPU worker)
    flaw_check(question) -> list[str]                          (empty list = passes)
    report(question, reason) -> Question                        (suspends the question)
"""
from modules.assessment.flaw_filter import flaw_check
from modules.assessment.drafting import draft_questions
from modules.assessment.reports import report

__all__ = ["flaw_check", "draft_questions", "report"]
