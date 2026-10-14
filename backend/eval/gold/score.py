"""Score a run's mentions and roles against a hand-labelled gold file.

    python eval/gold/score.py --run runs/tiny_ds
    python eval/gold/score.py --run runs/tiny_ds --gold eval/gold/tiny_ds.json --json

Only segments marked done in the gold file are scored, so a half-labelled gold set
already gives numbers. Concept names are compared after lower-casing and joining words
with underscores (as merge.exact_name does), after applying the gold file's `aliases`.

- mentions: (segment, concept) pairs
- roles:    (segment, concept, role) triples, overall and per role
Precision = found in both / found by the run; recall = found in both / in the gold set.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contracts import load_artifact  # noqa: E402

ROLES = ("teach", "use", "review", "forward")


def slug(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def prf(run: set, gold: set) -> dict:
    both = len(run & gold)
    p = both / len(run) if run else 0.0
    r = both / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
            "run": len(run), "gold": len(gold), "both": both}


def score(mentions, gold: dict) -> dict:
    done = {sid for sid, s in gold["segments"].items() if s.get("done")}
    alias = {slug(k): slug(v) for k, v in gold.get("aliases", {}).items()}
    name = lambda n: alias.get(slug(n), slug(n))

    run_pairs, run_triples = set(), set()
    for m in mentions:
        if m.segment_id in done:
            run_pairs.add((m.segment_id, name(m.concept_name)))
            if m.role is not None:
                run_triples.add((m.segment_id, name(m.concept_name), m.role.value))
    gold_pairs, gold_triples = set(), set()
    for sid in done:
        for c in gold["segments"][sid]["concepts"]:
            gold_pairs.add((sid, name(c["name"])))
            gold_triples.add((sid, name(c["name"]), c["role"]))
    return {
        "segments_scored": len(done),
        "mentions": prf(run_pairs, gold_pairs),
        "roles": prf(run_triples, gold_triples),
        "by_role": {r: prf({t for t in run_triples if t[2] == r}, {t for t in gold_triples if t[2] == r})
                    for r in ROLES},
    }


def report(result: dict, total_segments: int, out=print) -> None:
    out(f"segments scored: {result['segments_scored']} of {total_segments} (done in the gold file)")
    out(f"{'':12s}{'precision':>10s}{'recall':>8s}{'f1':>7s}{'run':>6s}{'gold':>6s}{'both':>6s}")
    rows = [("mentions", result["mentions"]), ("roles", result["roles"])]
    rows += [(f"  {r}", v) for r, v in result["by_role"].items()]
    for label, v in rows:
        out(f"{label:12s}{v['precision']:>10.2f}{v['recall']:>8.2f}{v['f1']:>7.2f}"
            f"{v['run']:>6d}{v['gold']:>6d}{v['both']:>6d}")


def main(argv=None, out=print) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--gold", help="gold file (default eval/gold/<playlist>.json)")
    p.add_argument("--json", action="store_true", help="print the scores as JSON")
    a = p.parse_args(argv)
    run = Path(a.run)
    m_files = sorted(run.glob("*_mentions.json"))
    s_files = sorted(run.glob("*_segments.json"))
    if not m_files or not s_files:
        out(f"{run} has no mentions or segments artifact")
        return 1
    graph = sorted(run.glob("*_graph.json"))
    playlist_id = json.loads(graph[-1].read_text())["playlist_id"] if graph else run.name
    gold_path = Path(a.gold) if a.gold else ROOT / "eval" / "gold" / f"{playlist_id}.json"
    if not gold_path.exists():
        out(f"no gold file {gold_path}; make one with eval/gold/label.py --run {run}")
        return 1
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    result = score(load_artifact("mentions", m_files[-1]), gold)   # the last, role-labelled one
    if a.json:
        out(json.dumps(result, indent=2))
    else:
        report(result, len(load_artifact("segments", s_files[-1])), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
