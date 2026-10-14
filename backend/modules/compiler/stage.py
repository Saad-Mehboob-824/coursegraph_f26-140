"""The plug interface every pipeline stage implements, and the registry of plugs.

A stage declares the artifacts it needs and the one artifact it produces. The pipeline
passes it those artifacts by name, saves what it returns, and moves on. Two plugs for
the same step (for example transcribe.captions and transcribe.whisper) must produce the
same artifact type, so they can be swapped in the config file.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol, runtime_checkable


@dataclass
class PipelineContext:
    run_dir: Path
    playlist_path: Path | None = None
    params: dict[str, Any] = field(default_factory=dict)   # per-stage settings from the config
    log: list[str] = field(default_factory=list)
    # called with ("log", line) and ("progress", (done, total, detail)); the compile worker
    # turns these into live progress for the web app
    listener: Callable[[str, Any], None] | None = None

    def info(self, msg: str) -> None:
        self.log.append(msg)
        # a Windows console cannot print every character in titles and transcripts
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(f"  {msg}".encode(enc, "replace").decode(enc))
        if self.listener:
            self.listener("log", msg)

    def progress(self, done: int, total: int, detail: str = "") -> None:
        """How far the stage is, for example ("video", 3 of 12). Stages call it as they go."""
        if self.listener:
            self.listener("progress", (done, total, detail))


@runtime_checkable
class Stage(Protocol):
    name: ClassVar[str]          # "step.variant", e.g. "edges.evidence"
    needs: ClassVar[tuple[str, ...]]
    produces: ClassVar[str]

    def run(self, ctx: PipelineContext, **inputs: Any) -> Any: ...


REGISTRY: dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator that makes a plug available to config files."""
    for attr in ("name", "needs", "produces"):
        if not hasattr(cls, attr):
            raise TypeError(f"{cls.__name__} must define {attr}")
    if cls.name in REGISTRY:
        raise ValueError(f"duplicate stage name {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


def get_stage(name: str) -> Stage:
    from modules.compiler import stages  # noqa: F401  (imports register every plug)
    if name not in REGISTRY:
        raise KeyError(f"unknown stage {name!r}; run `python -m modules.compiler.cli list`")
    return REGISTRY[name]()
