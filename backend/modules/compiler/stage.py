"""The plug interface every pipeline stage implements, and the registry of plugs.

A stage declares the artifacts it needs and the one artifact it produces. The pipeline
passes it those artifacts by name, saves what it returns, and moves on. Two plugs for
the same step (for example segment.sentence_windows and segment.embedding_drop) must
produce the same artifact type, so they can be swapped in the config file.

New in v1.1: a stage can save side artifacts with ctx.save(name, data). They land next to
the main artifact as NN_<step>.<name>.json, so every decision a stage made (what merged,
what was dropped, which edge was pruned and why) can be read back after the run.
"""
from __future__ import annotations
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol, runtime_checkable


def _json_default(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


@dataclass
class PipelineContext:
    run_dir: Path
    playlist_path: Path | None = None
    params: dict[str, Any] = field(default_factory=dict)   # per-stage settings from the config
    log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stage_index: int = 0
    stage_name: str = ""
    # called with ("log", line) and ("progress", (done, total, detail)); the compile worker
    # turns these into live progress for the web app
    listener: Callable[[str, Any], None] | None = None
    side_artifacts: list[str] = field(default_factory=list)

    def info(self, msg: str) -> None:
        self.log.append(msg)
        # a Windows console cannot print every character in titles and transcripts
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(f"  {msg}".encode(enc, "replace").decode(enc))
        if self.listener:
            self.listener("log", msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self.info(f"WARNING {msg}")

    def progress(self, done: int, total: int, detail: str = "") -> None:
        """How far the stage is, for example ("video", 3 of 12). Stages call it as they go."""
        if self.listener:
            self.listener("progress", (done, total, detail))

    @property
    def step(self) -> str:
        return self.stage_name.split(".")[0] if self.stage_name else "stage"

    def save(self, name: str, data: Any) -> Path | None:
        """Save a side artifact (a log of decisions) as NN_<step>.<name>.json."""
        if not self.run_dir:
            return None
        Path(self.run_dir).mkdir(parents=True, exist_ok=True)
        path = Path(self.run_dir) / f"{self.stage_index:02d}_{self.step}.{name}.json"
        path.write_text(json.dumps(data, indent=1, default=_json_default, ensure_ascii=False),
                        encoding="utf-8")
        self.side_artifacts.append(path.name)
        return path

    def fixture_dir(self) -> Path | None:
        """The folder of the playlist file, where fixture plugs look for their data."""
        return Path(self.playlist_path).parent if self.playlist_path else None


@runtime_checkable
class Stage(Protocol):
    name: ClassVar[str]          # "step.variant", e.g. "edges.evidence"
    needs: ClassVar[tuple[str, ...]]
    produces: ClassVar[str]

    def run(self, ctx: PipelineContext, **inputs: Any) -> Any: ...


REGISTRY: dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator that makes a plug available to config files. It also makes sure a
    context knows which stage runs in it (a test may call run() directly), so side
    artifacts are always named after the stage."""
    for attr in ("name", "needs", "produces"):
        if not hasattr(cls, attr):
            raise TypeError(f"{cls.__name__} must define {attr}")
    if cls.name in REGISTRY:
        raise ValueError(f"duplicate stage name {cls.name}")
    original = cls.run

    def run(self, ctx: PipelineContext, **inputs: Any):
        if not ctx.stage_name:
            ctx.stage_name = self.name
        return original(self, ctx, **inputs)

    run.__doc__, run.__name__ = original.__doc__, original.__name__
    cls.run = run
    REGISTRY[cls.name] = cls
    return cls


def get_stage(name: str) -> Stage:
    from modules.compiler import stages  # noqa: F401  (imports register every plug)
    if name not in REGISTRY:
        raise KeyError(f"unknown stage {name!r}; run `python -m modules.compiler.cli list`")
    return REGISTRY[name]()
