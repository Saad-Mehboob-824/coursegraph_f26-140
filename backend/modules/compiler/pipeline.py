"""Runs the stages named in a config file, saving every artifact to the run folder.

Every stage's main artifact is NN_<artifact>.json; its side artifacts (decision logs) are
NN_<step>.<name>.json; manifest.json lists all of them with timings and warnings, so a
run can be audited file by file.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import yaml
from contracts import CourseGraph, dump_artifact, load_artifact
from modules.compiler.stage import PipelineContext, get_stage


def load_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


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
    matches = sorted(run_dir.glob(f"[0-9][0-9]_{key}.json"))
    if not matches:
        raise FileNotFoundError(f"no saved artifact {key!r} in {run_dir}")
    return matches[-1]


def _count(value) -> int | None:
    if isinstance(value, list):
        return len(value)
    if hasattr(value, "concepts"):
        return len(value.concepts)
    if hasattr(value, "nodes"):
        return len(value.nodes)
    return None


def compile_run(config_path, playlist_path, run_dir, on_stage=None, overrides=None) -> dict:
    """Run every stage of the config and return every artifact by name. `on_stage(event)`
    (optional) is called when each stage starts, logs a line, reports progress, ends or
    fails, with a dict: index, total, name, status (running | done | failed), seconds,
    done, of, detail, log (its last log lines). `overrides` maps a plug name to params
    merged over the config's (tests use it to swap a backend)."""
    config = load_config(config_path)
    entries = stage_entries(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in run_dir.glob("[0-9][0-9]_*.json"):   # a previous compile into this folder
        old.unlink()
    (run_dir / "config.yaml").write_text(Path(config_path).read_text(encoding="utf-8"), encoding="utf-8")
    artifacts: dict = {}
    manifest = {"config": str(config_path), "playlist": str(playlist_path), "stages": []}
    notify = on_stage or (lambda event: None)
    for i, (name, params) in enumerate(entries, start=1):
        stage = get_stage(name)
        params = {**params, **((overrides or {}).get(name, {}))}
        ctx = PipelineContext(run_dir=run_dir, playlist_path=Path(playlist_path) if playlist_path else None,
                              params=params, stage_index=i, stage_name=name)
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
        except Exception as e:
            notify({**event, "status": "failed", "seconds": round(time.perf_counter() - t0, 3),
                    "log": ctx.log[-5:]})
            manifest["stages"].append({"index": i, "name": name, "status": "failed", "error": str(e),
                                       "seconds": round(time.perf_counter() - t0, 3),
                                       "warnings": ctx.warnings, "side_artifacts": ctx.side_artifacts})
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            raise
        seconds = round(time.perf_counter() - t0, 3)
        notify({**event, "status": "done", "seconds": seconds, "log": ctx.log[-5:]})
        artifacts[stage.produces] = result
        file = _artifact_file(run_dir, i, stage.produces)
        dump_artifact(stage.produces, result, file)
        manifest["stages"].append({"index": i, "name": name, "status": "done", "produces": stage.produces,
                                   "file": file.name, "count": _count(result), "seconds": seconds,
                                   "params": params, "warnings": ctx.warnings,
                                   "side_artifacts": ctx.side_artifacts})
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    timings = {st["name"]: st["seconds"] for st in manifest["stages"]}
    (run_dir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    if "graph" not in artifacts:
        raise RuntimeError("no stage produced 'graph'")
    return artifacts


def compile_playlist(config_path, playlist_path, run_dir, on_stage=None, overrides=None) -> CourseGraph:
    """v1's entry point: the course graph of a full run (see compile_run for the rest)."""
    return compile_run(config_path, playlist_path, run_dir, on_stage, overrides)["graph"]


def run_single_stage(stage_name: str, run_dir, config_path=None, overrides=None):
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
    params = {**params, **((overrides or {}).get(name, {}))}
    stage = get_stage(name)
    inputs = {k: load_artifact(k, _find_artifact(run_dir, k)) for k in stage.needs}
    playlist = None
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        ref = json.loads(manifest.read_text(encoding="utf-8")).get("playlist")
        playlist = Path(ref) if ref and Path(ref).exists() else None
    ctx = PipelineContext(run_dir=run_dir, playlist_path=playlist, params=params,
                          stage_index=index, stage_name=name)
    print(f"[{index:02d}] {name} (rerun)")
    result = stage.run(ctx, **inputs)
    dump_artifact(stage.produces, result, _artifact_file(run_dir, index, stage.produces))
    return result


def load_run(run_dir) -> dict:
    """Every main artifact saved in a run folder, by name (for the API and the scripts)."""
    run_dir = Path(run_dir)
    out = {}
    for path in sorted(run_dir.glob("[0-9][0-9]_*.json")):
        key = path.name[3:-5]
        if "." in key:
            continue                      # a side artifact
        try:
            out[key] = load_artifact(key, path)
        except KeyError:
            continue
    return out
