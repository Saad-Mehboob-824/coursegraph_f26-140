"""Label a gold set by hand, one segment at a time, from a compiled run folder.

    python eval/gold/label.py --run runs/tiny_ds
    python eval/gold/label.py --run runs/tiny_ds --start v2-s1      # jump to a segment

For each segment you record the concepts it mentions with their role (teach, use,
review, forward) and any prerequisite pairs it shows. The run's own mentions are shown
as suggestions; `accept` copies them in. Answers are saved to eval/gold/<playlist>.json
after every segment, and a later session resumes at the first unfinished segment.

Gold file:
    {"playlist_id": ..., "run": ..., "aliases": {"run name": "gold name"},
     "segments": {"v1-s1": {"done": true, "concepts": [{"name": "array", "role": "teach"}],
                            "prereqs": [["pointer", "array"]]}}}
"""
from __future__ import annotations
import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contracts import load_artifact  # noqa: E402

ROLES = {"t": "teach", "u": "use", "r": "review", "f": "forward",
         "teach": "teach", "use": "use", "review": "review", "forward": "forward"}
HELP = """  concept:role   add a concept; role is teach, use, review or forward (or t, u, r, f)
  a > b          a is a prerequisite of b
  accept         add the run's suggestions shown above
  - name         remove a concept (or a pair: - a > b)
  show           what you recorded for this segment
  n  (or Enter)  save and go to the next segment
  b              save and go back one segment
  q              save and quit
  ?              this help"""


def latest(run: Path, key: str) -> Path | None:
    found = sorted(run.glob(f"*_{key}.json"))
    return found[-1] if found else None


def playlist_of(run: Path) -> str:
    graph = latest(run, "graph")
    if graph:
        return json.loads(graph.read_text())["playlist_id"]
    return run.name


def load_gold(path: Path, playlist_id: str, run: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"playlist_id": playlist_id, "run": str(run), "aliases": {}, "segments": {}}


def save_gold(path: Path, gold: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gold, indent=2), encoding="utf-8")


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def show_segment(seg, k: int, n: int, suggestions: list, out) -> None:
    out("")
    out(f"=== {seg.id}  {mmss(seg.start)}-{mmss(seg.end)}  {seg.kind.value}  [{k} of {n}] ===")
    for line in textwrap.wrap(seg.text, 88):
        out("  " + line)
    if suggestions:
        out("Run says: " + ", ".join(f"{c} ({r})" for c, r in suggestions))


def show_entry(entry: dict, out) -> None:
    out("Recorded: " + (", ".join(f"{c['name']} ({c['role']})" for c in entry["concepts"]) or "none"))
    if entry["prereqs"]:
        out("Prerequisites: " + ", ".join(f"{a} > {b}" for a, b in entry["prereqs"]))


def label_segment(entry: dict, suggestions: list, ask, out) -> str:
    """Read commands for one segment. Returns 'next', 'back' or 'quit'."""
    while True:
        cmd = ask("> ").strip()
        if cmd in ("", "n"):
            entry["done"] = True
            return "next"
        if cmd in ("b", "q"):
            return {"b": "back", "q": "quit"}[cmd]
        if cmd == "?":
            out(HELP)
        elif cmd == "show":
            show_entry(entry, out)
        elif cmd == "accept":
            for name, role in suggestions:
                add_concept(entry, name, role)
            show_entry(entry, out)
        elif cmd.startswith("-"):
            target = cmd[1:].strip().lower()
            if ">" in target:
                pair = [x.strip() for x in target.split(">", 1)]
                entry["prereqs"] = [p for p in entry["prereqs"] if p != pair]
            else:
                entry["concepts"] = [c for c in entry["concepts"] if c["name"] != target]
            show_entry(entry, out)
        elif ">" in cmd:
            a, b = (x.strip().lower() for x in cmd.split(">", 1))
            if a and b and a != b and [a, b] not in entry["prereqs"]:
                entry["prereqs"].append([a, b])
            show_entry(entry, out)
        elif ":" in cmd:
            name, role = (x.strip().lower() for x in cmd.rsplit(":", 1))
            if not name or role not in ROLES:
                out("  role must be teach, use, review or forward (t, u, r, f)")
                continue
            add_concept(entry, name, ROLES[role])
            show_entry(entry, out)
        else:
            out("  not understood; type ? for help")


def add_concept(entry: dict, name: str, role: str) -> None:
    item = {"name": name, "role": role}
    if item not in entry["concepts"]:
        entry["concepts"].append(item)


def main(argv=None, ask=input, out=print) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder, e.g. runs/tiny_ds")
    p.add_argument("--gold", help="gold file (default eval/gold/<playlist>.json)")
    p.add_argument("--start", help="segment id to start from")
    a = p.parse_args(argv)
    run = Path(a.run)
    seg_file = latest(run, "segments")
    if not seg_file:
        out(f"no segments artifact in {run}")
        return 1
    segments = load_artifact("segments", seg_file)
    playlist_id = playlist_of(run)
    gold_path = Path(a.gold) if a.gold else ROOT / "eval" / "gold" / f"{playlist_id}.json"
    gold = load_gold(gold_path, playlist_id, run)
    suggest: dict[str, list] = {}
    m_file = latest(run, "mentions")
    for m in (load_artifact("mentions", m_file) if m_file else []):
        pair = (m.concept_name.lower(), m.role.value if m.role else "use")
        if pair not in suggest.setdefault(m.segment_id, []):
            suggest[m.segment_id].append(pair)

    ids = [s.id for s in segments]
    if a.start:
        if a.start not in ids:
            out(f"no segment {a.start}")
            return 1
        k = ids.index(a.start)
    else:
        k = next((i for i, sid in enumerate(ids) if not gold["segments"].get(sid, {}).get("done")), len(ids))
    out(f"{len(ids)} segments; {sum(1 for s in gold['segments'].values() if s.get('done'))} done; "
        f"saving to {gold_path}. Type ? for help.")
    while 0 <= k < len(ids):
        seg = segments[k]
        entry = gold["segments"].setdefault(seg.id, {"done": False, "concepts": [], "prereqs": []})
        show_segment(seg, k + 1, len(ids), suggest.get(seg.id, []), out)
        if entry["concepts"] or entry["prereqs"]:
            show_entry(entry, out)
        step = label_segment(entry, suggest.get(seg.id, []), ask, out)
        save_gold(gold_path, gold)
        if step == "quit":
            break
        k = max(0, k - 1) if step == "back" else k + 1
    done = sum(1 for s in gold["segments"].values() if s.get("done"))
    out(f"saved {gold_path}: {done} of {len(ids)} segments done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
