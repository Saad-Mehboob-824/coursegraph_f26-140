"""Side-by-side numbers for a v1.1 run and the v1 run of the same course.

    python scripts/compare_with_v1.py --run runs/neso --course neso_linked_list

The v1 numbers come from fixtures/courses/<course>/v1_stats.json (written by
make_fixtures_from_v1.py from the real v1 run), so v1 need not be on disk.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ROWS = [("videos", "videos"), ("segments", "segments"), ("mentions", "mentions"), ("concepts", "concepts"),
        ("taught", "taught"), ("hidden (never taught)", "hidden"), ("hidden %", "hidden_pct"),
        ("mentioned once", "mentioned_once"), ("mentioned once %", "mentioned_once_pct"),
        ("isolated (no edge)", "isolated"), ("isolated %", "isolated_pct"),
        ("edges", "edges"), ("enforced", "enforced"), ("max degree", "max_degree"),
        ("duplicate name groups", "duplicate_name_groups"), ("names containing another", "names_containing_another"),
        ("teach %", "teach_pct"), ("forward %", "forward_pct")]


def table(v1: dict, v11: dict) -> str:
    lines = [f"{'':28s} {'v1':>12s} {'v1.1':>12s}", "-" * 54]
    for label, key in ROWS:
        a, b = v1.get(key, ""), v11.get(key, "")
        if isinstance(a, list):
            a = len(a)
        if isinstance(b, list):
            b = len(b)
        lines.append(f"{label:28s} {str(a):>12s} {str(b):>12s}")
    lines.append("")
    lines.append("edge probability histogram")
    keys = sorted(set(v1.get("probability_histogram", {})) | set(v11.get("probability_histogram", {})), key=float)
    for k in keys:
        lines.append(f"  {k:>6s} {str(v1.get('probability_histogram', {}).get(k, 0)):>12s} "
                     f"{str(v11.get('probability_histogram', {}).get(k, 0)):>12s}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a v1.1 run folder")
    ap.add_argument("--course", required=True, help="fixture course name (fixtures/courses/<name>)")
    a = ap.parse_args()
    reports = sorted(Path(a.run).glob("[0-9][0-9]_report.json"))
    if not reports:
        raise SystemExit(f"no report in {a.run}; run the pipeline with report.summary first")
    v11 = json.loads(reports[-1].read_text(encoding="utf-8"))["summary"]
    v1_path = ROOT / "fixtures" / "courses" / a.course / "v1_stats.json"
    v1 = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else {}
    print(table(v1, v11))


if __name__ == "__main__":
    main()
