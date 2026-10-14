"""Remediation after two misses: the prerequisite that is most likely missing.
Score = edge probability x (1 - p_known). Capped at two attempts per concept."""
from contracts import CourseGraph, MasteryState, RemediationTarget

MAX_ATTEMPTS = 2


def remediation_target(graph: CourseGraph, states: dict[str, MasteryState],
                       concept_id: str, attempts: int) -> RemediationTarget | None:
    if attempts >= MAX_ATTEMPTS:
        return None                              # flag the concept instead
    prereqs = graph.prereqs_of(concept_id)
    if not prereqs:
        return None
    best = max(prereqs, key=lambda e: e.probability * (1 - states[e.prereq].p_known))
    c = graph.concept(best.prereq)
    if not c.taught:
        return RemediationTarget(concept_id=c.id, segment_id=None, external=True,
                                 reason="used in the playlist but never taught")
    return RemediationTarget(concept_id=c.id, segment_id=c.teaching_segment_id,
                             reason=f"edge {best.prereq} -> {concept_id}, p={best.probability:.2f}")
