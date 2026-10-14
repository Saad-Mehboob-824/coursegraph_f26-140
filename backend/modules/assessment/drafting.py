"""Question drafting with the LLM. TODO (owner: M2): prompt Qwen with the concept's
teaching segment, ask for k-option multiple choice, tag concept ids, run flaw_check."""
from contracts import CourseGraph, Question


def draft_questions(graph: CourseGraph, concept_id: str, n: int = 3) -> list[Question]:
    raise NotImplementedError("question drafting runs on the GPU worker; not written yet")
