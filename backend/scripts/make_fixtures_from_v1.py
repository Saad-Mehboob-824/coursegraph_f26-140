"""Turn the real runs of coursegraph_v-1 into v1.1 fixtures.

For each v1 run folder given (runs/job-1, runs/job-2 ...) it writes
fixtures/courses/<name>/
    playlist.json          playlist id, title, channel, the videos in order
    transcripts/<id>.json  the transcript v1 made (Whisper medium on the lab, or captions)
    mentions.json          every mention Qwen3-8B returned (concept, quote, role, time), the
                           table the oracle LLM adapter answers from
    v1_stats.json          the numbers of the v1 graph, for scripts/compare_with_v1.py
and copies a handful of raw replies from v1's cache/llm into fixtures/llm/raw_replies/.

    python scripts/make_fixtures_from_v1.py --v1 D:/CourseGraph/coursegraph_v-1/backend
        --run job-1=neso_linked_list --run job-2=copula_short_course
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def v1_stats(graph: dict, mentions: list[dict]) -> dict:
    concepts, edges = graph["concepts"], graph["edges"]
    deg = Counter()
    for e in edges:
        deg[e["prereq"]] += 1
        deg[e["target"]] += 1
    per = Counter(m["concept_name"] for m in mentions)
    names = sorted(per)

    def norm(n):
        return re.sub(r"s$", "", re.sub(r"[^a-z0-9 ]", "", n.lower())).replace(" ", "")
    groups = {}
    for n in names:
        groups.setdefault(norm(n), []).append(n)
    dups = [v for v in groups.values() if len(v) > 1]
    contain = sum(1 for a in names for b in names
                  if a != b and len(a) > len(b) + 2 and re.search(r"\b" + re.escape(b) + r"\b", a))
    n = max(len(concepts), 1)
    roles = Counter(m.get("role") for m in mentions)
    return {
        "videos": len(graph["videos"]), "segments": len(graph["segments"]), "mentions": len(mentions),
        "concepts": len(concepts), "taught": sum(1 for c in concepts if c["taught"]),
        "hidden": sum(1 for c in concepts if not c["taught"]),
        "hidden_pct": round(100 * sum(1 for c in concepts if not c["taught"]) / n),
        "mentioned_once": sum(1 for c in concepts if per[c["name"]] <= 1),
        "mentioned_once_pct": round(100 * sum(1 for c in concepts if per[c["name"]] <= 1) / n),
        "isolated": sum(1 for c in concepts if deg[c["id"]] == 0),
        "isolated_pct": round(100 * sum(1 for c in concepts if deg[c["id"]] == 0) / n),
        "edges": len(edges), "enforced": sum(1 for e in edges if e["status"] == "enforced"),
        "soft": sum(1 for e in edges if e["status"] == "soft"),
        "probability_histogram": {str(k): v for k, v in sorted(Counter(round(e["probability"], 2) for e in edges).items())},
        "max_degree": max(deg.values()) if deg else 0,
        "duplicate_name_groups": dups, "names_containing_another": contain,
        "roles": dict(roles),
        "teach_pct": round(100 * roles.get("teach", 0) / max(len(mentions), 1)),
        "forward_pct": round(100 * roles.get("forward", 0) / max(len(mentions), 1)),
    }


def export(v1: Path, job: str, name: str) -> None:
    run = v1 / "runs" / job
    graph = read(run / "08_graph.json")
    videos = read(run / "01_videos.json")
    transcripts = read(run / "02_transcripts.json")
    segments = read(run / "03_segments.json")
    mentions = read(run / "05_mentions.json")
    playlist_meta = {}
    pl = v1 / "cache" / "playlists" / f"{graph['playlist_id']}.json"
    if pl.exists():
        playlist_meta = read(pl)
    out = ROOT / "fixtures" / "courses" / name
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    (out / "playlist.json").write_text(json.dumps({
        "playlist_id": graph["playlist_id"],
        "title": playlist_meta.get("title", name),
        "channel": playlist_meta.get("channel", ""),
        "_about": f"From coursegraph_v-1 {run.name}; transcripts in transcripts/<video_id>.json",
        "videos": [{"id": v["id"], "title": v["title"], "duration_s": v["duration_s"]} for v in videos],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    for t in transcripts:
        (out / "transcripts" / f"{t['video_id']}.json").write_text(json.dumps({
            "video_id": t["video_id"], "source": t["source"], "language": "en",
            "segments": [{"start": c["start"], "end": c["end"], "text": c["text"]} for c in t["chunks"]],
        }, ensure_ascii=False), encoding="utf-8")
    video_of = {s["id"]: s["video_id"] for s in segments}
    paths = read(run / "role_paths.json") if (run / "role_paths.json").exists() else {}
    cue = sum(1 for v in paths.values() if v.startswith("cue"))
    table = {
        "_about": (f"Every mention Qwen3-8B (lab GPU API, 4-bit) returned for this playlist in "
                   f"coursegraph_v-1 {run.name}, with the role it then labelled. role_source says "
                   "whether the LLM chose the role or v1's cue rule did (bare 'later' and 'recall', "
                   f"which v1.1 does not trust: {cue} of {len(mentions)} here). The oracle LLM "
                   "adapter answers extraction prompts from this table."),
        "mentions": [{"video_id": video_of[m["segment_id"]], "segment_id": m["segment_id"],
                      "concept": m["concept_name"], "quote": m["quote"], "role": m.get("role"),
                      "role_source": paths.get(m["id"], "llm"), "time": m["time"]} for m in mentions],
        "same": {},
    }
    (out / "mentions.json").write_text(json.dumps(table, indent=0, ensure_ascii=False), encoding="utf-8")
    (out / "v1_stats.json").write_text(json.dumps(v1_stats(graph, mentions), indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{name}: {len(videos)} videos, {len(transcripts)} transcripts, {len(mentions)} mentions "
          f"-> {out} ({size // 1024} KB)")


def copy_raw_replies(v1: Path, n: int) -> None:
    src = sorted((v1 / "cache" / "llm").glob("*.json"))
    dest = ROOT / "fixtures" / "llm" / "raw_replies"
    dest.mkdir(parents=True, exist_ok=True)
    kept = 0
    for f in src:
        d = read(f)
        if not d.get("model", "").startswith("remote:qwen3"):
            continue
        shutil.copy(f, dest / f.name)
        kept += 1
        if kept >= n:
            break
    (dest / "README.md").write_text(
        "Raw replies of Qwen3-8B on the lab GPU API, copied from coursegraph_v-1/backend/cache/llm\n"
        "(each file: model, seconds, reply). Used by the tests of the reply parser; the v1 prompts\n"
        "they answered are not stored (the cache is keyed by their hash).\n", encoding="utf-8")
    print(f"{kept} raw replies -> {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True, help="coursegraph_v-1/backend")
    ap.add_argument("--run", action="append", default=[], help="job-N=fixture_name")
    ap.add_argument("--raw", type=int, default=12)
    a = ap.parse_args()
    v1 = Path(a.v1)
    for spec in a.run:
        job, name = spec.split("=")
        export(v1, job, name)
    copy_raw_replies(v1, a.raw)


if __name__ == "__main__":
    main()
