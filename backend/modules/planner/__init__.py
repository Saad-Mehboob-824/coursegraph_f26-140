"""D. Adaptive Planner (owner: M3). No language model.

Public interface:
    plan(graph, states, budget_minutes, goals=None) -> StudyPlan
    goal_closure(graph, goals) -> goal concepts plus their enforced prerequisites
    remediation_target(graph, states, concept_id, attempts) -> RemediationTarget
"""
from modules.planner.solver import goal_closure, plan
from modules.planner.remediation import remediation_target

__all__ = ["plan", "goal_closure", "remediation_target"]
