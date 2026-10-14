"""Command line for the compiler.

    python -m modules.compiler.cli list
    python -m modules.compiler.cli run --config C --playlist P --out runs/X
    python -m modules.compiler.cli run-stage edges --run runs/X
"""
from __future__ import annotations
import argparse
from modules.compiler.pipeline import compile_playlist, run_single_stage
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
    a = p.parse_args(argv)

    if a.cmd == "list":
        get_stage("edges.evidence")          # forces every plug to register
        for name in sorted(REGISTRY):
            cls = REGISTRY[name]
            status = "TODO" if getattr(cls, "todo", False) else "ready"
            print(f"{name:32s} {status:6s} needs={list(cls.needs)} -> {cls.produces}")
    elif a.cmd == "run":
        g = compile_playlist(a.config, a.playlist, a.out)
        print(f"done: {len(g.concepts)} concepts, {len(g.edges)} edges -> {a.out}")
    else:
        run_single_stage(a.stage, a.run, a.config)


if __name__ == "__main__":
    main()
