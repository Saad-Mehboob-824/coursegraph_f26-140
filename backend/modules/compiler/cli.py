"""Command line for the compiler.

    python -m modules.compiler.cli list
    python -m modules.compiler.cli run --config C --playlist P --out runs/X
    python -m modules.compiler.cli run-stage edges --run runs/X
    python -m modules.compiler.cli report --run runs/X
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from modules.compiler.pipeline import compile_run, run_single_stage
from modules.compiler.stage import REGISTRY, get_stage


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="compiler")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show every registered plug")
    r = sub.add_parser("run", help="compile a playlist")
    r.add_argument("--config", required=True)
    r.add_argument("--playlist", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("run-stage", help="rerun one stage from saved artifacts")
    s.add_argument("stage")
    s.add_argument("--run", required=True)
    s.add_argument("--config")
    t = sub.add_parser("report", help="print the report of a finished run")
    t.add_argument("--run", required=True)
    a = p.parse_args(argv)

    if a.cmd == "list":
        get_stage("edges.evidence")          # forces every plug to register
        for name in sorted(REGISTRY):
            cls = REGISTRY[name]
            status = "TODO" if getattr(cls, "todo", False) else "ready"
            print(f"{name:32s} {status:6s} needs={list(cls.needs)} -> {cls.produces}")
    elif a.cmd == "run":
        arts = compile_run(a.config, a.playlist, a.out)
        g = arts["graph"]
        print(f"done: {len(g.concepts)} concepts, {len(g.edges)} edges -> {a.out}")
        if "report" in arts:
            print(json.dumps(arts["report"].get("summary", {}), indent=1))
    elif a.cmd == "run-stage":
        run_single_stage(a.stage, a.run, a.config)
    else:
        found = sorted(Path(a.run).glob("[0-9][0-9]_report.json"))
        if not found:
            raise SystemExit(f"no report in {a.run}")
        print(json.dumps(json.loads(found[-1].read_text(encoding="utf-8")), indent=1))


if __name__ == "__main__":
    main()
