"""Adaptive placement: ask the question expected to remove the most uncertainty.

For a candidate concept c the learner either answers right or wrong, with the
probabilities BKT gives: P(right) = p(1 - slip) + (1 - p) guess. For each outcome the real
update (tracing.update, placement context, so no learning step) gives the new estimates.
The uncertainty that matters is the binary entropy, in bits, of the estimates of c and the
concepts linked to it (its prerequisites and dependents):

    gain(c) = H(before) - [P(right) H(after right) + P(wrong) H(after wrong)]

so "this question removes 1.2 bits" is the expected entropy reduction. The question with
the highest gain is asked; placement stops at `limit` questions or when no question would
remove `min_gain` bits. A "Don't know" answer is handled by update() as usual; it is
not one of the outcomes here, since the learner chooses it rather than the model.

The older rule (the concept we are least sure of, hidden prerequisites first) stays as
method="uncertainty": a fallback, and a baseline for the evaluation.
"""
from __future__ import annotations
import math
from typing import NamedTuple
from contracts import CourseGraph, MasteryState, Response
from modules.learner_model.tracing import update

CONFIDENT_LOW, CONFIDENT_HIGH = 0.15, 0.85
MIN_GAIN_BITS = 0.05


class PlacementChoice(NamedTuple):
    concept_id: str
    gain_bits: float                 # expected entropy removed; 0.0 for the uncertainty rule
    method: str                      # information_gain | uncertainty
    runner_up: str | None = None
    runner_up_gain_bits: float = 0.0


def entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def linked(graph: CourseGraph, concept_id: str) -> list[str]:
    """The concept and every concept one edge away, in either direction."""
    out = [concept_id]
    for e in graph.prereqs_of(concept_id) + graph.dependents_of(concept_id):
        other = e.prereq if e.target == concept_id else e.target
        if other not in out:
            out.append(other)
    return out


def expected_gain(states: dict[str, MasteryState], graph: CourseGraph, concept_id: str) -> float:
    scope = linked(graph, concept_id)
    before = sum(entropy(states[c].p_known) for c in scope)
    bkt = graph.concept(concept_id).bkt
    p = states[concept_id].p_known
    p_right = p * (1 - bkt.p_slip) + (1 - p) * bkt.p_guess
    after = 0.0
    for correct, prob in ((True, p_right), (False, 1 - p_right)):
        new = update(states, graph, Response(question_id="expected", concept_id=concept_id,
                                             correct=correct, context="placement"))
        after += prob * sum(entropy(new[c].p_known) for c in scope)
    return before - after


def _by_uncertainty(states, graph, asked) -> str | None:
    open_ = [c for c in graph.concepts if c.id not in asked
             and CONFIDENT_LOW < states[c.id].p_known < CONFIDENT_HIGH]
    if not open_:
        return None
    hidden = [c for c in open_ if not c.taught]
    pool = hidden or open_
    return max(pool, key=lambda c: states[c.id].p_known * (1 - states[c.id].p_known)).id


def choose_placement(states: dict[str, MasteryState], graph: CourseGraph, asked: list[str],
                     limit: int = 12, method: str = "information_gain",
                     min_gain: float = MIN_GAIN_BITS) -> PlacementChoice | None:
    """The next placement question, with how much it is expected to tell us; None when
    placement is done."""
    if len(asked) >= limit:
        return None
    if method == "uncertainty":
        cid = _by_uncertainty(states, graph, asked)
        return PlacementChoice(cid, 0.0, "uncertainty") if cid else None
    if method != "information_gain":
        raise ValueError(f"unknown placement method {method!r}")
    gains = sorted(((expected_gain(states, graph, c.id), c.id) for c in graph.concepts
                    if c.id not in asked), reverse=True)
    if not gains or gains[0][0] < min_gain:
        return None
    best_gain, best = gains[0]
    runner_gain, runner = gains[1] if len(gains) > 1 else (0.0, None)
    return PlacementChoice(best, round(best_gain, 3), "information_gain", runner, round(runner_gain, 3))


def next_placement_concept(states: dict[str, MasteryState], graph: CourseGraph,
                           asked: list[str], limit: int = 12,
                           method: str = "information_gain") -> str | None:
    choice = choose_placement(states, graph, asked, limit, method)
    return choice.concept_id if choice else None
