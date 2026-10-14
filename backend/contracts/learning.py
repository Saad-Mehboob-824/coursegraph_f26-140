"""Learner-side shapes: questions, answers, mastery, plans."""
from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, Field


class Question(BaseModel):
    id: str
    concept_ids: list[str]       # concepts this question tests
    stem: str
    options: list[str]
    answer_index: int
    source_segment_id: str | None = None
    status: str = "active"       # draft | active | suspended | removed


class Response(BaseModel):
    question_id: str
    concept_id: str              # concept being assessed by this answer
    correct: bool = False
    dont_know: bool = False      # learner pressed "Don't know"
    context: str = "checkpoint"  # placement | checkpoint


class MasteryStatus(str, Enum):
    unassessed = "unassessed"
    estimating = "estimating"
    not_mastered = "notMastered"
    learning = "learning"
    checkpoint_pending = "checkpointPending"
    needs_remediation = "needsRemediation"
    mastered = "mastered"
    flagged = "flagged"


class MasteryState(BaseModel):
    concept_id: str
    p_known: float
    misses_in_row: int = 0
    remediation_attempts: int = 0
    status: MasteryStatus = MasteryStatus.unassessed


class PlanItem(BaseModel):
    concept_id: str
    segment_id: str | None
    est_minutes: float
    kind: str = "watch"          # watch | checkpoint


class StudyPlan(BaseModel):
    items: list[PlanItem] = Field(default_factory=list)
    budget_minutes: float
    total_minutes: float = 0.0
    solver: str = "greedy"       # greedy | ortools


class RemediationTarget(BaseModel):
    concept_id: str              # the prerequisite to study
    segment_id: str | None       # its teaching segment, if the playlist teaches it
    external: bool = False       # True when the playlist never teaches it
    reason: str = ""
