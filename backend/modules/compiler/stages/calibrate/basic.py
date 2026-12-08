"""Repair and calibrate: cut cycles at the weakest edge (course order breaks ties), mark
trusted edges, title the segments, and build the graph with its statistics."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
from contracts import CourseGraph, EdgeStatus
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.ingest.youtube import playlist_id_from


def playlist_meta(ref) -> tuple[str, str]:
    """(playlist id, title). A fixture file names them inside; otherwise the job gave a
    YouTube playlist URL or id."""
    try:
        if ref and Path(ref).is_file():
            data = json.loads(Path(ref).read_text(encoding="utf-8"))
            return data.get("playlist_id", "unknown"), data.get("title", "")
    except OSError:                 # a URL is not a valid Windows path
        pass
    try:
        return playlist_id_from(str(ref)), ""
    except ValueError:
        return "unknown", ""


def playlist_id_of(ref) -> str:
    """The playlist id alone (v1's helper; the API and the tests use it)."""
    return playlist_meta(ref)[0]


def find_cycle(edges):
    graph: dict[str, list] = {}
    for e in edges:
        graph.setdefault(e.prereq, []).append(e)
    state, stack = {}, []

    def dfs(node):
        state[node] = 1
        for e in graph.get(node, []):
            stack.append(e)
            if state.get(e.target) == 1:
                start = next(i for i, x in enumerate(stack) if x.prereq == e.target)
                return stack[start:]
            if state.get(e.target) is None:
                found = dfs(e.target)
                if found:
                    return found
            stack.pop()
        state[node] = 2
        return None

    for n in sorted(graph):
        if state.get(n) is None:
            c = dfs(n)
            if c:
                return c
    return None


@register
class BasicCalibrate:
    name = "calibrate.basic"
    needs = ("videos", "segments", "concepts", "edges")
    produces = "graph"

    def run(self, ctx: PipelineContext, videos, segments, concepts, edges):
        enforce_at = float(ctx.params.get("enforce_at", 0.8))
        by_id = {c.id: c for c in concepts}
        cut = []
        live = list(edges)
        while (cycle := find_cycle(live)):
            def backwardness(e):
                a, b = by_id.get(e.prereq), by_id.get(e.target)
                if a and b and a.taught and b.taught:
                    return (a.unit, a.taught_at or 0) > (b.unit, b.taught_at or 0)
                return False
            weakest = min(cycle, key=lambda e: (e.probability, not backwardness(e), e.prereq, e.target))
            ctx.info(f"cycle cut at {weakest.prereq} -> {weakest.target} ({weakest.probability})")
            cut.append({"prereq": weakest.prereq, "target": weakest.target, "probability": weakest.probability,
                        "cycle": [f"{e.prereq}->{e.target}" for e in cycle]})
            live.remove(weakest)
        out = [e.model_copy(update={"status": EdgeStatus.enforced if e.probability >= enforce_at
                                    else EdgeStatus.soft}) for e in live]
        ctx.save("cycles", cut)

        # segment titles from the concepts taught there, strongest first
        taught_in: dict[str, list] = defaultdict(list)
        for c in concepts:
            if c.teaching_segment_id:
                taught_in[c.teaching_segment_id].append(c)
        titled = []
        for s in segments:
            names = [c.name for c in sorted(taught_in.get(s.id, []), key=lambda c: (-c.importance, c.taught_at or 0))]
            title = ", ".join(n.capitalize() for n in names[:2])
            if len(names) > 2:
                title += f" +{len(names) - 2}"
            titled.append(s.model_copy(update={"title": title}))

        ref = ctx.params.get("playlist") or ctx.playlist_path
        playlist_id, title = playlist_meta(ref) if ref else ("unknown", "")
        degree: dict[str, int] = defaultdict(int)
        for e in out:
            degree[e.prereq] += 1
            degree[e.target] += 1
        stats = {
            "videos": len(videos), "segments": len(segments), "concepts": len(concepts),
            "taught": sum(1 for c in concepts if c.taught),
            "hidden": sum(1 for c in concepts if not c.taught),
            "edges": len(out), "enforced": sum(1 for e in out if e.status == EdgeStatus.enforced),
            "isolated": sum(1 for c in concepts if degree[c.id] == 0),
            "max_degree": max(degree.values()) if degree else 0,
            "cycles_cut": len(cut),
        }
        ctx.info(f"graph: {stats}")
        return CourseGraph(course_id=f"course-{playlist_id}", playlist_id=playlist_id, title=title,
                           videos=videos, segments=titled, concepts=concepts, edges=out, stats=stats)
