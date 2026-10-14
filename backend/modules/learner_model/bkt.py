"""Bayesian Knowledge Tracing for one concept. Pure functions, tested against hand values.

Outcomes: correct, wrong, or dont_know. A "Don't know" is a wrong answer with no
chance of a lucky guess; the only doubt left is a knower pressing it anyway
(DONT_KNOW_SLIP). It never sets p to 0, so the estimate can still recover.
"""
from contracts import BKTParams

MASTERY_THRESHOLD = 0.95
DONT_KNOW_SLIP = 0.05


def bkt_posterior(p: float, params: BKTParams, outcome: str) -> float:
    """P(known | observation), before the learning transition."""
    if outcome == "correct":
        num = p * (1 - params.p_slip)
        den = num + (1 - p) * params.p_guess
    elif outcome == "wrong":
        num = p * params.p_slip
        den = num + (1 - p) * (1 - params.p_guess)
    elif outcome == "dont_know":
        num = p * DONT_KNOW_SLIP
        den = num + (1 - p)
    else:
        raise ValueError(outcome)
    return num / den


def bkt_learn(p: float, params: BKTParams) -> float:
    """Learning transition after a practice opportunity."""
    return p + (1 - p) * params.p_learn
