"""Compile every evaluation playlist ahead of time, while the lab GPU API is up.

    python scripts/precompile.py                                   # eval/playlists.txt
    python scripts/precompile.py --playlists my_list.txt --config configs/pipeline.remote.yaml
    python scripts/precompile.py --force                           # recompile finished ones

The playlists file has one playlist URL or id (or fixture path) per line; # starts a
comment. Each playlist goes to runs/<playlist id>/; one that already has a graph is
skipped. If the lab API stops answering, the script stops and says so: run it again when
the lab PC is back, and the cached captions, transcripts and LLM replies make the rerun
cheap. A table of stage timings is printed at the end.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.compiler import GpuUnavailable, compile_playlist  # noqa: E402
from modules.compiler.stages.calibrate.basic import playlist_id_of  # noqa: E402  (tooling)


def read_playlists(path: Path) -> list[str]:
    lines = (l.split("#", 1)[0].strip() for l in path.read_text(encoding="utf-8").splitlines())
    return [l for l in lines if l]


def main(argv=None, out=print) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--playlists", default=str(ROOT / "eval" / "playlists.txt"))
    p.add_argument("--config", default=str(ROOT / "configs" / "pipeline.remote.yaml"))
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--force", action="store_true", help="recompile playlists that have a graph")
    a = p.parse_args(argv)
    playlists = read_playlists(Path(a.playlists))
    if not playlists:
        out(f"no playlists in {a.playlists}")
        return 1
    done = []
    for ref in playlists:
        run = Path(a.runs) / playlist_id_of(ref)
        if any(run.glob("*_graph.json")) and not a.force:
            out(f"skip {ref}: already compiled in {run}")
            continue
        out(f"compile {ref} -> {run}")
        t0 = time.perf_counter()
        try:
            graph = compile_playlist(a.config, ref, run)
        except GpuUnavailable as e:
            out(f"STOPPED: the lab GPU API is unreachable ({e}). Run this again when the lab "
                "PC is on; finished stages are cached.")
            return 2
        done.append((ref, run, len(graph.concepts), len(graph.edges), time.perf_counter() - t0))
    for ref, run, n_c, n_e, secs in done:
        timings = json.loads((run / "timings.json").read_text())
        out(f"{run.name}: {n_c} concepts, {n_e} edges, {secs:.0f} s total")
        for stage, s in timings.items():
            out(f"    {stage:34s} {s:9.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
