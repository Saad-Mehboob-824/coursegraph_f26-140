"""Runs the stages named in a config file, saving every artifact to the run folder."""
from __future__ import annotations
import json
import time
from pathlib import Path
import yaml
from contracts import CourseGraph, dump_artifact, load_artifact
from modules.compiler.stage import PipelineContext, get_stage


def load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text())


def stage_entries(config: dict) -> list[tuple[str, dict]]:
    """Config stages may be a plain name or {name: {params}}."""
    out = []
    for entry in config["stages"]:
        if isinstance(entry, str):
            out.append((entry, {}))
        else:
            (name, params), = entry.items()
            out.append((name, params or {}))
    return out


def pipeline_stages(config_path) -> list[str]:
    """The plug names a config runs, in order."""
    return [name for name, _ in stage_entries(load_config(config_path))]


def _artifact_file(run_dir: Path, index: int, key: str) -> Path:
    return run_dir / f"{index:02d}_{key}.json"


def _find_artifact(run_dir: Path, key: str) -> Path:
    matches = sorted(run_dir.glob(f"*_{key}.json"))
    if not matches:
        raise FileNotFoundError(f"no saved artifact {key!r} in {run_dir}")
    return matches[-1]


def compile_playlist(config_path, playlist_path, run_dir, on_stage=None) -> CourseGraph:
    """Run every stage of the config. `on_stage(event)` (optional) is called when each stage
    starts, logs a line, reports progress, ends or fails, with a dict: index, total, name,
    status (running | done | failed), seconds, done, of, detail (how far the stage is),
    log (its last log lines). The compile worker turns these into live progress."""
    config = load_config(config_path)
    entries = stage_entries(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in run_dir.glob("[0-9][0-9]_*.json"):   # a previous compile into this folder
        old.unlink()
    (run_dir / "config.yaml").write_text(Path(config_path).read_text())
    artifacts: dict = {}
    timings = {}
    notify = on_stage or (lambda event: None)
    for i, (name, params) in enumerate(entries, start=1):
        stage = get_stage(name)
        ctx = PipelineContext(run_dir=run_dir, playlist_path=Path(playlist_path), params=params)
        event = {"index": i, "total": len(entries), "name": name, "status": "running",
                 "seconds": 0.0, "done": 0, "of": 0, "detail": "", "log": []}
        t0 = time.perf_counter()

        def listen(kind, payload, event=event, ctx=ctx, t0=t0):
            if kind == "progress":
                event["done"], event["of"], event["detail"] = payload
            event["log"] = ctx.log[-5:]
            event["seconds"] = round(time.perf_counter() - t0, 3)
            notify(dict(event))

        ctx.listener = listen
        missing = [k for k in stage.needs if k not in artifacts]
        if missing:
            raise RuntimeError(f"stage {name} needs {missing}, which no earlier stage produced")
        print(f"[{i:02d}] {name}")
        notify(dict(event))
        try:
            result = stage.run(ctx, **{k: artifacts[k] for k in stage.needs})
        except Exception:
            notify({**event, "status": "failed", "seconds": round(time.perf_counter() - t0, 3),
                    "log": ctx.log[-5:]})
            raise
        timings[name] = round(time.perf_counter() - t0, 3)
        notify({**event, "status": "done", "seconds": timings[name], "log": ctx.log[-5:]})
        artifacts[stage.produces] = result
        dump_artifact(stage.produces, result, _artifact_file(run_dir, i, stage.produces))
    (run_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    if "graph" not in artifacts:
        raise RuntimeError("the last stage must produce 'graph'")
    return artifacts["graph"]


def run_single_stage(stage_name: str, run_dir, config_path=None):
    """Rerun one stage from the artifacts a previous run saved. Use it to debug a plug."""
    run_dir = Path(run_dir)
    config_path = config_path or run_dir / "config.yaml"
    entries = stage_entries(load_config(config_path))
    # accept "edges" (step) or "edges.evidence" (exact plug)
    matches = [(i, n, p) for i, (n, p) in enumerate(entries, start=1)
               if n == stage_name or n.split(".")[0] == stage_name]
    if not matches:
        raise KeyError(f"{stage_name!r} is not in {config_path}")
    index, name, params = matches[0]
    stage = get_stage(name)
    inputs = {k: load_artifact(k, _find_artifact(run_dir, k)) for k in stage.needs}
    ctx = PipelineContext(run_dir=run_dir, params=params)
    print(f"[{index:02d}] {name} (rerun)")
    result = stage.run(ctx, **inputs)
    dump_artifact(stage.produces, result, _artifact_file(run_dir, index, stage.produces))
    return result
