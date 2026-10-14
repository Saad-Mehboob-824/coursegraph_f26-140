"""Study path within a time budget. This greedy version respects enforced edges and
skips mastered concepts; it is the fallback and the baseline. With `goals`, the path
covers only the goal concepts and every enforced prerequisite they need (followed
through the graph); without, the whole course. TODO (owner M3): add the
OR-Tools model in solver_ortools.py and choose it when ortools is installed."""
from collections.abc import Iterable
from contracts import CourseGraph, EdgeStatus, MasteryState, PlanItem, StudyPlan
from modules.learner_model import MASTERY_THRESHOLD

CHECKPOINT_MINUTES = 2.0


def _minutes(graph: CourseGraph, concept_id: str) -> float:
    c = graph.concept(concept_id)
    if not c.teaching_segment_id:
        return 0.0
    s = graph.segment(c.teaching_segment_id)
    return (s.end - s.start) / 60 + CHECKPOINT_MINUTES


def goal_closure(graph: CourseGraph, goals: Iterable[str]) -> set[str]:
    """The goals and, transitively, every concept they enforce as a prerequisite."""
    enforced = [e for e in graph.edges if e.status == EdgeStatus.enforced]
    seen, stack = set(), list(goals)
    while stack:
        cid = stack.pop()
        if cid in seen:
            continue
        seen.add(cid)
        stack += [e.prereq for e in enforced if e.target == cid]
    return seen


def plan(graph: CourseGraph, states: dict[str, MasteryState], budget_minutes: float,
         goals: Iterable[str] | None = None) -> StudyPlan:
    scope = goal_closure(graph, goals) if goals is not None else {c.id for c in graph.concepts}
    todo = {c.id for c in graph.concepts
            if c.id in scope and c.taught and states[c.id].p_known < MASTERY_THRESHOLD}
    enforced = [e for e in graph.edges if e.status == EdgeStatus.enforced]
    order: list[str] = []
    placed: set[str] = set()
    while todo:
        ready = [c for c in todo
                 if all(e.prereq in placed or e.prereq not in todo
                        for e in enforced if e.target == c)]
        if not ready:                    # only possible if the graph has a cycle
            ready = list(todo)
        # earliest in the playlist first, so the path follows the instructor's order
        nxt = min(ready, key=lambda c: graph.segment(graph.concept(c).teaching_segment_id).start
                  + 10_000 * [v.id for v in graph.videos].index(
                      graph.segment(graph.concept(c).teaching_segment_id).video_id))
        order.append(nxt); placed.add(nxt); todo.discard(nxt)

    items, total = [], 0.0
    for cid in order:
        m = _minutes(graph, cid)
        if total + m > budget_minutes:
            break
        items.append(PlanItem(concept_id=cid, segment_id=graph.concept(cid).teaching_segment_id,
                              est_minutes=round(m, 2)))
        total += m
    return StudyPlan(items=items, budget_minutes=budget_minutes, total_minutes=round(total, 2))
