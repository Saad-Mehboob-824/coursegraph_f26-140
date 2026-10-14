"""The compiled course: what the Course Compiler produces and everyone else reads."""
from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, Field

COURSE_GRAPH_VERSION = "0.1"


class Video(BaseModel):
    id: str                      # YouTube video id
    title: str
    position: int                # order in the playlist
    duration_s: float = 0.0


class TranscriptChunk(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    video_id: str
    source: str                  # "captions" or "asr"
    chunks: list[TranscriptChunk]


class SegmentKind(str, Enum):
    lecture = "lecture"
    recap = "recap"
    preview = "preview"


class Segment(BaseModel):
    id: str                      # e.g. "v1-s3"
    video_id: str
    start: float
    end: float
    text: str
    kind: SegmentKind = SegmentKind.lecture


class Role(str, Enum):
    teach = "teach"              # explained here
    use = "use"                  # relied on without explanation
    review = "review"            # recapped
    forward = "forward"          # promised for later


class Mention(BaseModel):
    id: str
    segment_id: str
    concept_name: str            # surface form as spoken
    quote: str
    time: float
    role: Role | None = None     # filled by the label_roles stage
    confidence: float = 1.0


class BKTParams(BaseModel):
    p_init: float = 0.2
    p_learn: float = 0.15
    p_guess: float = 0.25        # 1/k for a k-option question
    p_slip: float = 0.1


class Concept(BaseModel):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    definition: str = ""
    taught: bool                 # False = hidden prerequisite (used but never taught)
    teaching_segment_id: str | None = None
    bkt: BKTParams = Field(default_factory=BKTParams)


class EdgeStatus(str, Enum):
    proposed = "proposed"
    soft = "soft"                # used as a weighted preference
    enforced = "enforced"        # hard constraint for the planner
    rejected = "rejected"


class Edge(BaseModel):
    prereq: str                  # concept id that must come first
    target: str                  # concept id that depends on it
    probability: float           # calibrated confidence that the edge is real
    evidence_mention_id: str | None = None
    status: EdgeStatus = EdgeStatus.proposed


class CourseGraph(BaseModel):
    """The shared course-graph JSON. Fixed in Iteration 1."""
    version: str = COURSE_GRAPH_VERSION
    course_id: str
    playlist_id: str
    videos: list[Video]
    segments: list[Segment]
    concepts: list[Concept]
    edges: list[Edge]

    def concept(self, concept_id: str) -> Concept:
        return next(c for c in self.concepts if c.id == concept_id)

    def prereqs_of(self, concept_id: str, min_probability: float = 0.0) -> list[Edge]:
        return [e for e in self.edges
                if e.target == concept_id and e.status != EdgeStatus.rejected
                and e.probability >= min_probability]

    def dependents_of(self, concept_id: str, min_probability: float = 0.0) -> list[Edge]:
        return [e for e in self.edges
                if e.prereq == concept_id and e.status != EdgeStatus.rejected
                and e.probability >= min_probability]

    def segment(self, segment_id: str) -> Segment:
        return next(s for s in self.segments if s.id == segment_id)
