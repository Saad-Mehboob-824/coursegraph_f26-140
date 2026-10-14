"""Repair and calibrate: cut cycles at the weakest edge, mark trusted edges, build the graph."""
import json
from pathlib import Path
from contracts import CourseGraph, EdgeStatus, load_artifact
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.ingest.youtube import playlist_id_from


def playlist_id_of(ref) -> str:
    """A fixture file names its playlist id inside; otherwise the job gave a YouTube
    playlist URL or id."""
    try:
        if Path(ref).is_file():
            return json.loads(Path(ref).read_text())["playlist_id"]
    except OSError:             # a URL is not a valid Windows path
        pass
    try:
        return playlist_id_from(str(ref))
    except ValueError:
        return "unknown"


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

    for n in list(graph):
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
        live = list(edges)
        while (cycle := find_cycle(live)):
            weakest = min(cycle, key=lambda e: e.probability)
            ctx.info(f"cycle cut at {weakest.prereq} -> {weakest.target}")
            live.remove(weakest)
        out = [e.model_copy(update={"status": EdgeStatus.enforced if e.probability >= enforce_at
                                    else EdgeStatus.soft}) for e in live]
        ref = ctx.params.get("playlist") or ctx.playlist_path
        playlist_id = playlist_id_of(ref) if ref else "unknown"
        return CourseGraph(course_id=f"course-{playlist_id}", playlist_id=playlist_id,
                           videos=videos, segments=segments, concepts=concepts, edges=out)
