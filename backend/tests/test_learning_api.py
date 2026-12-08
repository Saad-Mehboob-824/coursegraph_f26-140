"""API tests for the learner-engine routes: /responses, /placement/next and /plan.
The graph is the fixed engine-test graph; nothing touches the database."""
import pytest
from fastapi.testclient import TestClient
from modules.learner_model import initial_states
from modules.platform.api.main import app


@pytest.fixture
def c():
    return TestClient(app)


@pytest.fixture
def graph_json(tiny_graph):
    return tiny_graph.model_dump(mode="json")


def dump(states):
    return {k: v.model_dump(mode="json") for k, v in states.items()}


def test_response_updates_mastery_and_sends_back_after_two_misses(c, tiny_graph, graph_json):
    states = dump(initial_states(tiny_graph))
    before = states["linked_list"]["p_known"]
    miss = {"question_id": "q", "concept_id": "linked_list", "correct": False}
    r = c.post("/responses", json={"graph": graph_json, "states": states, "response": miss}).json()
    assert r["states"]["linked_list"]["p_known"] < before and r["remediation"] is None
    r = c.post("/responses", json={"graph": graph_json, "states": r["states"], "response": miss}).json()
    assert r["states"]["linked_list"]["misses_in_row"] == 2 and r["remediation"] is not None


def test_placement_asks_the_highest_gain_question_first(c, tiny_graph, graph_json):
    r = c.post("/placement/next", json={"graph": graph_json}).json()
    assert r["done"] is False and r["method"] == "information_gain"
    assert r["concept_id"] in {x.id for x in tiny_graph.concepts}
    assert r["gain_bits"] >= r["runner_up_gain_bits"] > 0


def test_placement_never_repeats_a_question_and_stops_at_the_limit(c, graph_json):
    first = c.post("/placement/next", json={"graph": graph_json}).json()["concept_id"]
    second = c.post("/placement/next", json={"graph": graph_json, "asked": [first]}).json()
    assert second["concept_id"] != first
    done = c.post("/placement/next", json={"graph": graph_json, "asked": [first], "limit": 1}).json()
    assert done == {**done, "done": True, "concept_id": None}


def test_placement_rejects_an_unknown_method(c, graph_json):
    assert c.post("/placement/next", json={"graph": graph_json, "method": "random"}).status_code == 422


def test_plan_puts_enforced_prerequisites_first_and_skips_mastered(c, tiny_graph, graph_json):
    r = c.post("/plan", json={"graph": graph_json, "budget_minutes": 1000}).json()
    order = [i["concept_id"] for i in r["items"]]
    assert order and r["total_minutes"] <= 1000
    for e in tiny_graph.edges:
        if e.status.value == "enforced" and e.prereq in order and e.target in order:
            assert order.index(e.prereq) < order.index(e.target)
    states = dump(initial_states(tiny_graph))
    states[order[0]]["p_known"] = 0.99
    again = c.post("/plan", json={"graph": graph_json, "states": states, "budget_minutes": 1000}).json()
    assert order[0] not in [i["concept_id"] for i in again["items"]]


def test_plan_respects_the_budget_and_goals(c, tiny_graph, graph_json):
    tight = c.post("/plan", json={"graph": graph_json, "budget_minutes": 0}).json()
    assert tight["items"] == []
    goal = c.post("/plan", json={"graph": graph_json, "budget_minutes": 1000, "goals": ["linked_list"]}).json()
    assert "linked_list" in [i["concept_id"] for i in goal["items"]]
    bad = c.post("/plan", json={"graph": graph_json, "goals": ["no_such_concept"]})
    assert bad.status_code == 422
