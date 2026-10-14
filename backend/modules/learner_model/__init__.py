"""C. Learner Model (owner: M2). No language model.

Public interface:
    initial_states(graph) -> dict[concept_id, MasteryState]
    update(states, graph, response) -> dict[concept_id, MasteryState]
    next_placement_concept(states, graph, asked) -> concept_id | None
    choose_placement(states, graph, asked) -> PlacementChoice | None   (with expected bits)
    expected_gain(states, graph, concept_id) -> bits
"""
from modules.learner_model.bkt import bkt_posterior, bkt_learn, MASTERY_THRESHOLD
from modules.learner_model.tracing import initial_states, update
from modules.learner_model.placement import (PlacementChoice, choose_placement, expected_gain,
                                              next_placement_concept)

__all__ = ["bkt_posterior", "bkt_learn", "MASTERY_THRESHOLD",
           "initial_states", "update", "next_placement_concept", "choose_placement",
           "expected_gain", "PlacementChoice"]
