import pytest
from contracts import BKTParams, Response
from modules.learner_model import (bkt_posterior, choose_placement, expected_gain, initial_states,
                                  next_placement_concept, update)

P = BKTParams(p_init=0.5, p_learn=0.1, p_guess=0.25, p_slip=0.1)


def test_bkt_matches_hand_calculation():
    # correct: 0.5*0.9 / (0.5*0.9 + 0.5*0.25) = 0.45/0.575
    assert bkt_posterior(0.5, P, "correct") == pytest.approx(0.7826, abs=1e-4)
    # wrong:   0.5*0.1 / (0.05 + 0.5*0.75) = 0.05/0.425
    assert bkt_posterior(0.5, P, "wrong") == pytest.approx(0.1176, abs=1e-4)
    # don't know: 0.5*0.05 / (0.025 + 0.5)
    assert bkt_posterior(0.5, P, "dont_know") == pytest.approx(0.0476, abs=1e-4)


def test_dont_know_is_stronger_than_wrong_but_never_zero():
    assert 0 < bkt_posterior(0.5, P, "dont_know") < bkt_posterior(0.5, P, "wrong")


def test_miss_lowers_prerequisites(tiny_graph):
    s = initial_states(tiny_graph)
    before = s["pointer"].p_known
    s2 = update(s, tiny_graph, Response(question_id="q", concept_id="linked_list", correct=False))
    assert s2["pointer"].p_known < before
    assert s2["linked_list"].misses_in_row == 1


def test_uncertainty_fallback_asks_hidden_prerequisites_first(tiny_graph):
    s = initial_states(tiny_graph)
    for st in s.values():
        st.p_known = 0.5
    assert next_placement_concept(s, tiny_graph, asked=[], method="uncertainty") == "pointer"


def lone_concept_graph():
    from contracts import Concept, CourseGraph
    return CourseGraph(course_id="c", playlist_id="p", videos=[], segments=[], edges=[],
                       concepts=[Concept(id="a", name="a", taught=True, bkt=P)])


def test_expected_gain_matches_the_hand_calculation():
    # p = 0.5: P(right) = 0.575 -> 0.7826 (H 0.7553); P(wrong) = 0.425 -> 0.1176 (H 0.5225)
    # gain = 1 - (0.575 * 0.7553 + 0.425 * 0.5225) = 0.3436 bits
    g = lone_concept_graph()
    s = initial_states(g)
    s["a"].p_known = 0.5
    assert expected_gain(s, g, "a") == pytest.approx(0.3436, abs=1e-3)


def test_a_settled_concept_is_worth_almost_nothing():
    g = lone_concept_graph()
    s = initial_states(g)
    s["a"].p_known = 0.995
    assert expected_gain(s, g, "a") < 0.05
    assert choose_placement(s, g, asked=[]) is None          # placement is done


def test_linked_concepts_add_to_the_gain(tiny_graph):
    s = initial_states(tiny_graph)
    for st in s.values():
        st.p_known = 0.5
    linked = expected_gain(s, tiny_graph, "linked_list")      # moves pointer and node too
    alone = lone_concept_graph()
    sa = initial_states(alone)
    sa["a"].p_known = 0.5
    assert linked > expected_gain(sa, alone, "a")


def test_information_gain_picks_the_best_question_and_names_the_runner_up(tiny_graph):
    s = initial_states(tiny_graph)
    for st in s.values():
        st.p_known = 0.5
    choice = choose_placement(s, tiny_graph, asked=[])
    gains = {c.id: expected_gain(s, tiny_graph, c.id) for c in tiny_graph.concepts}
    assert choice.method == "information_gain"
    assert choice.gain_bits == pytest.approx(max(gains.values()), abs=1e-3)
    assert choice.runner_up != choice.concept_id and choice.runner_up_gain_bits <= choice.gain_bits
    assert next_placement_concept(s, tiny_graph, asked=[]) == choice.concept_id


def test_asked_concepts_and_the_limit_are_respected(tiny_graph):
    s = initial_states(tiny_graph)
    first = choose_placement(s, tiny_graph, asked=[]).concept_id
    assert choose_placement(s, tiny_graph, asked=[first]).concept_id != first
    assert choose_placement(s, tiny_graph, asked=["x"] * 12) is None
