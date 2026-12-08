"""A readable map, computed once: nodes grouped by the video that teaches them, groups
stacked in course order, rows capped, and views small enough to read.

- Group 0, "Assumed before the course", holds concepts the course uses but never teaches;
  group k holds the concepts taught in video k. Groups are the collapsible units.
- Inside a group, nodes are ordered by the time they are taught, then nudged by the mean
  column of their prerequisites in earlier groups (three passes) so edges run straighter
  without losing the course order; rows wrap at `max_per_row`.
- Prerequisite edges therefore run downwards (earlier video above later video), which is
  what a learner expects of a course map.
- Views: "all" and one per unit, each holding the unit's concepts plus their direct
  prerequisites and dependents in other units, capped at `max_nodes_per_view` by keeping
  the strongest links. The renderer shows one view at a time.

Params: max_per_row (6), node_gap (160), row_gap (74), group_gap (48), header (38),
max_nodes_per_view (40), min_group_width (3).
"""
from __future__ import annotations
import math
from collections import defaultdict
from contracts import EdgeStatus, Layout, LayoutGroup, LayoutNode, LayoutView
from modules.compiler.stage import PipelineContext, register


@register
class LayeredLayout:
    name = "layout.layered"
    needs = ("graph",)
    produces = "layout"

    def run(self, ctx: PipelineContext, graph):
        p = ctx.params
        per_row = max(1, int(p.get("max_per_row", 6)))
        node_gap, row_gap = float(p.get("node_gap", 160)), float(p.get("row_gap", 74))
        group_gap, header = float(p.get("group_gap", 48)), float(p.get("header", 38))
        cap = int(p.get("max_nodes_per_view", 40))
        min_width = int(p.get("min_group_width", 3))
        edges = [e for e in graph.edges if e.status != EdgeStatus.rejected]
        prereqs: dict[str, list[str]] = defaultdict(list)
        dependents: dict[str, list[str]] = defaultdict(list)
        for e in edges:
            prereqs[e.target].append(e.prereq)
            dependents[e.prereq].append(e.target)

        # depth: longest prerequisite chain, by topological order
        depth: dict[str, int] = {}
        indeg = {c.id: len(prereqs[c.id]) for c in graph.concepts}
        queue = [c.id for c in graph.concepts if indeg[c.id] == 0]
        for cid in queue:
            depth[cid] = 0
        while queue:
            cid = queue.pop(0)
            for d in dependents[cid]:
                depth[d] = max(depth.get(d, 0), depth[cid] + 1)
                indeg[d] -= 1
                if indeg[d] == 0:
                    queue.append(d)

        videos = sorted(graph.videos, key=lambda v: v.position)
        members: dict[int, list] = defaultdict(list)
        for c in graph.concepts:
            members[c.unit if c.taught else 0].append(c)
        unit_ids = ([0] if members[0] else []) + [v.position + 1 for v in videos]
        width = max(per_row, min_width) * node_gap

        # order inside each group: taught time, then nudged towards the prerequisites' columns
        column: dict[str, float] = {}
        ordered: dict[int, list] = {}
        for unit in unit_ids:
            ordered[unit] = sorted(members[unit], key=lambda c: (c.taught_at or 0.0, c.name))
        for _ in range(3):
            for unit in unit_ids:
                group = ordered[unit]
                n = len(group)
                if n <= 1:
                    for c in group:
                        column[c.id] = 0.0
                    continue
                keys = {}
                for i, c in enumerate(group):
                    time_key = i / (n - 1)
                    above = [column[q] for q in prereqs[c.id] if q in column and q not in {g.id for g in group}]
                    keys[c.id] = 0.6 * time_key + 0.4 * (sum(above) / len(above) if above else time_key)
                group.sort(key=lambda c: (keys[c.id], c.taught_at or 0.0, c.name))
                for i, c in enumerate(group):
                    column[c.id] = (i % per_row) / max(per_row - 1, 1)

        nodes: list[LayoutNode] = []
        groups: list[LayoutGroup] = []
        y = 0.0
        title_of = {v.position + 1: v.title for v in videos}
        video_of = {v.position + 1: v.id for v in videos}
        for unit in unit_ids:
            group = ordered[unit]
            rows = max(1, math.ceil(len(group) / per_row))
            h = header + rows * row_gap
            ids = []
            for i, c in enumerate(group):
                row, col = divmod(i, per_row)
                in_row = min(per_row, len(group) - row * per_row)
                x = width / 2 + (col - (in_row - 1) / 2) * node_gap
                nodes.append(LayoutNode(id=c.id, x=round(x, 1), y=round(y + header + row_gap * (row + 0.5), 1),
                                        group=unit, row=row, col=col, depth=depth.get(c.id, 0),
                                        r=round(6 + 2 * c.importance + 1.6 * math.sqrt(len(dependents[c.id])), 1)))
                ids.append(c.id)
            groups.append(LayoutGroup(id=unit, title="Assumed before the course" if unit == 0 else title_of.get(unit, f"Video {unit}"),
                                      video_id=video_of.get(unit), x=0.0, y=round(y, 1), w=width, h=round(h, 1),
                                      node_ids=ids, collapsed=False))
            y += h + group_gap
        height = max(y - group_gap, 0.0)

        # views
        views = [LayoutView(id="all", title="Whole course", node_ids=[n.id for n in nodes], groups=unit_ids)]
        strength = {(e.prereq, e.target): e.probability for e in edges}
        for unit in unit_ids:
            if unit == 0:
                continue
            own = [c.id for c in ordered[unit]]
            own_set = set(own)
            linked: dict[str, float] = {}
            for cid in own:
                for q in prereqs[cid]:
                    if q not in own_set:
                        linked[q] = max(linked.get(q, 0), strength[(q, cid)])
                for d in dependents[cid]:
                    if d not in own_set:
                        linked[d] = max(linked.get(d, 0), strength[(cid, d)])
            extra = sorted(linked, key=lambda k: (-linked[k], k))[:max(cap - len(own), 0)]
            ids = own + extra
            group_ids = sorted({n.group for n in nodes if n.id in set(ids)})
            views.append(LayoutView(id=f"unit-{unit}", title=title_of.get(unit, f"Video {unit}"),
                                    node_ids=ids, groups=group_ids))
        ctx.info(f"{len(nodes)} nodes in {len(groups)} groups, {len(views)} views, "
                 f"{width:.0f} x {height:.0f}")
        return Layout(nodes=nodes, groups=groups, views=views, width=width, height=height,
                      params={"max_per_row": per_row, "node_gap": node_gap, "row_gap": row_gap,
                              "group_gap": group_gap, "header": header, "max_nodes_per_view": cap})
