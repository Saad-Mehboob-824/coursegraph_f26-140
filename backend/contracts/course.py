"""The compiled course: what the Course Compiler produces and everyone else reads.

Version 0.2 extends v1's 0.1. Every 0.1 field keeps its name and meaning, so a 0.1 graph
still loads; the new fields all have defaults and are filled by the v1.1 stages.
"""
from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, Field

COURSE_GRAPH_VERSION = "0.2"


class Video(BaseModel):
    id: str                      # YouTube video id, or a local file's stem
    title: str
    position: int                # order in the playlist, from 0
    duration_s: float = 0.0
    source: str = "youtube"      # youtube | file
    url: str = ""                # for source=file: what the player loads


class TranscriptChunk(BaseModel):
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    video_id: str
    source: str                  # captions | asr | fixture
    chunks: list[TranscriptChunk]
    language: str = "en"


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
    index: int = 0               # order inside its video, from 1
    title: str = ""              # short label from the concepts it teaches (merge fills it)
    cut_reason: str = ""         # why the segmenter started a segment here


class Line(BaseModel):
    n: int                       # 1-based line number inside the chunk
    start: float
    end: float
    text: str


class Chunk(BaseModel):
    """What one LLM call sees: part of a segment as timestamped lines, with overlap."""
    id: str                      # e.g. "v1-s3-c2"
    segment_id: str
    video_id: str
    index: int                   # order inside its segment, from 1
    start: float
    end: float
    lines: list[Line]
    overlap_lines: int = 0       # lines at the top also shown in the previous chunk

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines)


class Role(str, Enum):
    teach = "teach"              # explained here
    use = "use"                  # relied on without explanation
    review = "review"            # recapped
    forward = "forward"          # promised for later


class ConceptKind(str, Enum):
    data_structure = "data_structure"
    algorithm = "algorithm"
    technique = "technique"
    property = "property"
    notation = "notation"
    tool = "tool"
    math = "math"
    other = "other"


class Mention(BaseModel):
    id: str
    segment_id: str
    concept_name: str            # surface form as spoken
    quote: str
    time: float
    role: Role | None = None     # filled by extract (v1.1) or label_roles (v1)
    confidence: float = 1.0      # 1.0 exact quote, lower for a fuzzy match
    canonical: str = ""          # the LLM's canonical name; merge normalises it
    kind: ConceptKind = ConceptKind.other
    importance: int = 1          # 3 main topic of the chunk, 2 explained or needed, 1 passing
    definition: str = ""         # one sentence, only when the role is teach
    chunk_id: str = ""
    line: int | None = None      # line of the chunk the quote came from
    source: str = "llm"          # llm | rule | vocabulary | oracle
    role_source: str = ""        # llm | rule:<cue> | segment:<kind>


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
    kind: ConceptKind = ConceptKind.other
    importance: int = 1          # highest importance over its mentions
    mention_count: int = 0
    segment_count: int = 0       # distinct segments that mention it
    teach_count: int = 0         # teach mentions
    unit: int = 0                # 1-based video position of the teaching segment; 0 = never taught
    video_id: str | None = None
    taught_at: float | None = None   # seconds into that video


class EdgeStatus(str, Enum):
    proposed = "proposed"
    soft = "soft"                # used as a weighted preference
    enforced = "enforced"        # hard constraint for the planner
    rejected = "rejected"


class EdgeKind(str, Enum):
    prerequisite = "prerequisite"    # A taught earlier, used by the segment that teaches B
    external = "external"            # A never taught in the course, used by B's teaching


class Edge(BaseModel):
    prereq: str                  # concept id that must come first
    target: str                  # concept id that depends on it
    probability: float           # calibrated confidence that the edge is real
    evidence_mention_id: str | None = None
    status: EdgeStatus = EdgeStatus.proposed
    kind: EdgeKind = EdgeKind.prerequisite
    support: int = 1             # distinct teaching segments of the target that use the prereq
    reason: str = ""             # how the score was built


class CourseGraph(BaseModel):
    """The shared course-graph JSON."""
    version: str = COURSE_GRAPH_VERSION
    course_id: str
    playlist_id: str
    title: str = ""
    videos: list[Video]
    segments: list[Segment]
    concepts: list[Concept]
    edges: list[Edge]
    stats: dict = Field(default_factory=dict)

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
