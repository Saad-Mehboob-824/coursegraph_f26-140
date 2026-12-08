"""The numbers that say whether a run is clean, in the shape DIAGNOSIS.md uses, plus a
pointer to every side artifact, so a bad result can be traced to the stage that made it."""
from __future__ import annotations
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from contracts import EdgeStatus, Role
from modules.compiler.stage import PipelineContext, register


def duplicate_groups(names: list[str]) -> list[list[str]]:
    """Names that differ only by a trailing s or punctuation: what merge should have joined."""
    groups: dict[str, list[str]] = defaultdict(list)
    for n in names:
        groups[re.sub(r"s$", "", re.sub(r"[^a-z0-9 ]", "", n.lower())).replace(" ", "")].append(n)
    return [v for v in groups.values() if len(v) > 1]


def containing_pairs(names: list[str]) -> int:
    return sum(1 for a in names for b in names
               if a != b and len(a) > len(b) + 2 and re.search(r"\b" + re.escape(b) + r"\b", a))


def summarise(graph, mentions) -> dict:
    concepts, edges = graph.concepts, [e for e in graph.edges if e.status != EdgeStatus.rejected]
    degree: Counter = Counter()
    for e in edges:
        degree[e.prereq] += 1
        degree[e.target] += 1
    names = [c.name for c in concepts]
    probs = Counter(round(e.probability, 2) for e in edges)
    roles = Counter((m.role.value if m.role else "none") for m in mentions)
    n = max(len(concepts), 1)
    return {
        "videos": len(graph.videos), "segments": len(graph.segments), "mentions": len(mentions),
        "concepts": len(concepts),
        "taught": sum(1 for c in concepts if c.taught), "hidden": sum(1 for c in concepts if not c.taught),
        "hidden_pct": round(100 * sum(1 for c in concepts if not c.taught) / n),
        "mentioned_once": sum(1 for c in concepts if c.mention_count <= 1),
        "mentioned_once_pct": round(100 * sum(1 for c in concepts if c.mention_count <= 1) / n),
        "isolated": sum(1 for c in concepts if degree[c.id] == 0),
        "isolated_pct": round(100 * sum(1 for c in concepts if degree[c.id] == 0) / n),
        "edges": len(edges), "enforced": sum(1 for e in edges if e.status == EdgeStatus.enforced),
        "soft": sum(1 for e in edges if e.status == EdgeStatus.soft),
        "edges_by_kind": dict(Counter(e.kind.value for e in edges)),
        "probability_histogram": {str(k): v for k, v in sorted(probs.items())},
        "max_degree": max(degree.values()) if degree else 0,
        "mean_degree": round(sum(degree.values()) / n, 2),
        "duplicate_name_groups": duplicate_groups(names),
        "names_containing_another": containing_pairs(names),
        "roles": dict(roles),
        "teach_pct": round(100 * roles.get("teach", 0) / max(len(mentions), 1)),
        "forward_pct": round(100 * roles.get("forward", 0) / max(len(mentions), 1)),
        "cycles_cut": graph.stats.get("cycles_cut", 0),
    }


@register
class SummaryReport:
    name = "report.summary"
    needs = ("graph", "mentions")
    produces = "report"

    def run(self, ctx: PipelineContext, graph, mentions):
        summary = summarise(graph, mentions)
        hubs = sorted(graph.concepts, key=lambda c: -c.mention_count)[:15]
        side = {}
        manifest = Path(ctx.run_dir) / "manifest.json" if ctx.run_dir else None
        warnings = []
        if manifest and manifest.exists():
            for st in json.loads(manifest.read_text(encoding="utf-8")).get("stages", []):
                side[st["name"]] = st.get("side_artifacts", [])
                warnings += [f"{st['name']}: {w}" for w in st.get("warnings", [])]
        report = {
            "course": graph.title or graph.playlist_id,
            "summary": summary,
            "top_concepts": [{"id": c.id, "name": c.name, "mentions": c.mention_count, "unit": c.unit,
                              "taught": c.taught, "importance": c.importance, "degree": None} for c in hubs],
            "hidden_concepts": [c.name for c in graph.concepts if not c.taught],
            "side_artifacts": side,
            "warnings": warnings,
            "how_to_read": {
                "mentioned_once_pct": "share of concepts with one mention; v1 had 41% and 76%",
                "isolated_pct": "share of concepts with no edge; v1 had 33% and 39%",
                "hidden_pct": "share of concepts never taught; v1 had 35% and 58%",
                "duplicate_name_groups": "names merge should have joined; v1 had 1 and 15 groups",
                "probability_histogram": "v1 had 64% and 96% of edges at exactly 0.6",
            },
        }
        s = summary
        ctx.info(f"{s['concepts']} concepts ({s['hidden_pct']}% hidden, {s['mentioned_once_pct']}% single-mention, "
                 f"{s['isolated_pct']}% isolated), {s['edges']} edges ({s['enforced']} enforced), "
                 f"max degree {s['max_degree']}, {len(s['duplicate_name_groups'])} duplicate groups")
        return report
