from modules.learner_model import initial_states
from modules.planner import goal_closure, plan, remediation_target


def test_plan_respects_budget_and_skips_mastered(tiny_graph):
    s = initial_states(tiny_graph)
    s["array"].p_known = 0.99
    p = plan(tiny_graph, s, budget_minutes=60)
    ids = [i.concept_id for i in p.items]
    assert "array" not in ids and p.total_minutes <= 60


def test_remediation_points_to_hidden_prerequisite(tiny_graph):
    s = initial_states(tiny_graph)
    t = remediation_target(tiny_graph, s, "linked_list", attempts=0)
    assert t is not None
    assert remediation_target(tiny_graph, s, "linked_list", attempts=2) is None


def enforce_all(graph):
    from contracts import EdgeStatus
    return graph.model_copy(update={"edges": [e.model_copy(update={"status": EdgeStatus.enforced})
                                              for e in graph.edges]})


def test_goal_pulls_in_its_enforced_prerequisites_only(tiny_graph):
    g = enforce_all(tiny_graph)
    closure = goal_closure(g, ["stack"])
    assert "stack" in closure and "linked_list" in closure      # linked_list -> stack
    assert all(e.prereq in closure for e in g.edges if e.target in closure)    # closed
    assert closure != {c.id for c in g.concepts}                               # not everything
    ids = [i.concept_id for i in plan(g, initial_states(g), 600, goals=["stack"]).items]
    assert set(ids) <= closure and ids[-1] == "stack"
    assert ids.index("linked_list") < ids.index("stack")


def test_no_goals_means_the_whole_course(tiny_graph):
    s = initial_states(tiny_graph)
    assert plan(tiny_graph, s, 600) == plan(tiny_graph, s, 600, goals=None)
    assert plan(tiny_graph, s, 600, goals=[]).items == []
