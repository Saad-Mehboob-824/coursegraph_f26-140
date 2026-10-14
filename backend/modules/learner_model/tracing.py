"""Graph-aware tracing: BKT on the answered concept, then a share of the evidence
moves along prerequisite edges. The sharing rule here is a simple, explainable start
(owner M2 to replace with the version tested on Junyi)."""
from contracts import CourseGraph, MasteryState, MasteryStatus, Response
from modules.learner_model.bkt import MASTERY_THRESHOLD, bkt_learn, bkt_posterior

SHARE = 0.5          # how much of the evidence reaches a linked concept, times edge probability


def initial_states(graph: CourseGraph) -> dict[str, MasteryState]:
    return {c.id: MasteryState(concept_id=c.id, p_known=c.bkt.p_init) for c in graph.concepts}


def _outcome(r: Response) -> str:
    return "dont_know" if r.dont_know else ("correct" if r.correct else "wrong")


def update(states: dict[str, MasteryState], graph: CourseGraph, r: Response) -> dict[str, MasteryState]:
    states = {k: v.model_copy() for k, v in states.items()}
    concept = graph.concept(r.concept_id)
    s = states[r.concept_id]
    before = s.p_known
    after = bkt_posterior(before, concept.bkt, _outcome(r))
    if r.context == "checkpoint":
        after = bkt_learn(after, concept.bkt)
    s.p_known = after
    s.misses_in_row = 0 if r.correct else s.misses_in_row + 1
    if r.dont_know:
        s.misses_in_row = max(s.misses_in_row, 2)   # no slip allowance for an honest "don't know"
    s.status = MasteryStatus.mastered if after >= MASTERY_THRESHOLD else s.status

    delta = after - before
    # correct on B is evidence for its prerequisites; a miss on B is evidence against them
    linked = graph.prereqs_of(r.concept_id) if delta > 0 or not r.correct else []
    for e in linked:
        t = states[e.prereq]
        t.p_known = min(0.99, max(0.01, t.p_known + SHARE * e.probability * delta))
    return states
