"""Shared data shapes. Every module imports these and nothing else from other modules.

Changing a shape here changes the contract between modules: agree on it as a team,
then bump COURSE_GRAPH_VERSION.
"""
from contracts.course import (
    Video, TranscriptChunk, Transcript, Segment, SegmentKind,
    Role, Mention, BKTParams, Concept, EdgeStatus, Edge, CourseGraph,
    COURSE_GRAPH_VERSION,
)
from contracts.learning import (
    Question, Response, MasteryStatus, MasteryState, PlanItem, StudyPlan,
    RemediationTarget,
)
from contracts.artifacts import ARTIFACT_TYPES, dump_artifact, load_artifact

__all__ = [
    "Video", "TranscriptChunk", "Transcript", "Segment", "SegmentKind",
    "Role", "Mention", "BKTParams", "Concept", "EdgeStatus", "Edge", "CourseGraph",
    "COURSE_GRAPH_VERSION",
    "Question", "Response", "MasteryStatus", "MasteryState", "PlanItem", "StudyPlan",
    "RemediationTarget",
    "ARTIFACT_TYPES", "dump_artifact", "load_artifact",
]
