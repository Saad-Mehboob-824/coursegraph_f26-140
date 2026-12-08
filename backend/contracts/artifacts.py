"""What each pipeline artifact is, so any stage output can be saved and reloaded."""
from __future__ import annotations
import json
from pathlib import Path
from pydantic import TypeAdapter
from contracts.course import Video, Transcript, Segment, Chunk, Mention, Concept, Edge, CourseGraph
from contracts.layout import Layout

ARTIFACT_TYPES: dict[str, object] = {
    "videos": list[Video],
    "transcripts": list[Transcript],
    "segments": list[Segment],
    "chunks": list[Chunk],
    "mentions": list[Mention],
    "concepts": list[Concept],
    "edges": list[Edge],
    "graph": CourseGraph,
    "layout": Layout,
    "report": dict,
}


def dump_artifact(key: str, value, path: Path) -> None:
    adapter = TypeAdapter(ARTIFACT_TYPES[key])
    Path(path).write_text(json.dumps(adapter.dump_python(value, mode="json"), indent=2),
                          encoding="utf-8")


def load_artifact(key: str, path: Path):
    adapter = TypeAdapter(ARTIFACT_TYPES[key])
    return adapter.validate_python(json.loads(Path(path).read_text(encoding="utf-8")))
