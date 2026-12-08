"""Prerequisite edges from evidence, with direction, scores and pruning.

A candidate A -> B exists when a segment that teaches B (its teaching segment, or another
segment with a teach mention of B of importance 3) uses or reviews A, and
- A is not taught in that same segment (co-taught concepts are siblings, not prerequisites),
- A is taught earlier in the course than B (video order, then the time each is taught), or
  A is never taught in the course (then the edge's kind is "external"). Edges therefore
  always point forward in the course, so the graph of taught concepts has no cycles.
A "use" of A in a segment that teaches B but is taught *after* A's own teaching is the
normal case; A used before it is taught is a forward reference, not a prerequisite, and is
logged as such.

A second source (`use_definitions`, true): every word of A's name appears in B's
definition sentence, and A is taught before B or never taught.

Score: 0.55, +0.10 for each further teaching segment of B that uses A (up to +0.20),
+0.10 when the strongest mention of A there has importance 2 or 3, +0.10 when B's segment
reviews A ("last time we saw A"), +0.05 when A appears in B's definition; capped at 0.95.

Pruning, each step logged to `edges.pruned` with its reason:
- below `min_probability` (0.55);
- transitive: A -> C is dropped when A -> B and B -> C exist and A -> C is not clearly
  stronger than both (`transitive_margin`, 0.15);
- at most `max_prereqs` (6) incoming and `max_dependents` (10) outgoing per concept, the
  strongest kept.
All candidates with their scores go to `edges.candidates`.
"""
from __future__ import annotations
from collections import defaultdict
from contracts import Edge, EdgeKind, Role
from modules.compiler.normalise import tokens
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.edges.resolve import alias_map, resolve
from modules.compiler.stages.merge.canonical import segment_order


@register
class EvidenceEdges:
    name = "edges.evidence"
    needs = ("mentions", "concepts", "segments", "videos")
    produces = "edges"

    def run(self, ctx: PipelineContext, mentions, concepts, segments, videos):
        p = ctx.params
        base = float(p.get("base_probability", 0.55))
        min_p = float(p.get("min_probability", 0.55))
        margin = float(p.get("transitive_margin", 0.15))
        max_in, max_out = int(p.get("max_prereqs", 6)), int(p.get("max_dependents", 10))
        order = segment_order(segments, videos)
        by_id = {c.id: c for c in concepts}
        amap = alias_map(concepts)
        taught_pos = {c.id: (c.unit - 1, c.taught_at or 0.0) for c in concepts if c.taught and c.unit}

        resolved: list[tuple] = []
        for m in mentions:
            cid = resolve(m, amap)
            if cid:
                resolved.append((m, cid))
        in_segment: dict[str, list[tuple]] = defaultdict(list)
        teach_in: dict[str, set[str]] = defaultdict(set)          # segment -> concepts taught there
        for m, cid in resolved:
            in_segment[m.segment_id].append((m, cid))
            if m.role == Role.teach:
                teach_in[m.segment_id].add(cid)
        teaching_segments: dict[str, list[str]] = defaultdict(list)
        for c in concepts:
            if c.teaching_segment_id:
                teaching_segments[c.id].append(c.teaching_segment_id)
        for m, cid in resolved:
            if m.role == Role.teach and m.importance >= 3 and m.segment_id not in teaching_segments[cid]:
                teaching_segments[cid].append(m.segment_id)

        candidates: dict[tuple[str, str], dict] = {}
        skipped: list[dict] = []
        for b, segs in teaching_segments.items():
            for seg_id in segs:
                for m, a in in_segment.get(seg_id, []):
                    if a == b or m.role not in (Role.use, Role.review):
                        continue
                    if a in teach_in[seg_id]:
                        skipped.append({"prereq": a, "target": b, "segment": seg_id, "reason": "co-taught"})
                        continue
                    if a in taught_pos and taught_pos[a] >= taught_pos.get(b, order.get(seg_id, (0, 0.0))):
                        skipped.append({"prereq": a, "target": b, "segment": seg_id,
                                        "reason": "prereq taught later (forward reference)"})
                        continue
                    c = candidates.setdefault((a, b), {"segments": set(), "importance": 0, "review": False,
                                                       "evidence": m.id, "evidence_time": m.time})
                    c["segments"].add(seg_id)
                    c["importance"] = max(c["importance"], m.importance)
                    c["review"] = c["review"] or m.role == Role.review
                    if m.importance > by_id[a].importance - 10 and m.time < c["evidence_time"]:
                        c["evidence"], c["evidence_time"] = m.id, m.time

        # a concept named in another's definition ("a copula is a joint distribution with
        # uniform marginals") is a prerequisite too, when the course order allows it
        if p.get("use_definitions", True):
            name_tokens = {c.id: {w for w in tokens(c.name) if len(w) > 3} for c in concepts}
            for b_concept in concepts:
                if not b_concept.definition:
                    continue
                words = set(tokens(b_concept.definition))
                for a_concept in concepts:
                    a, b = a_concept.id, b_concept.id
                    if a == b or not name_tokens[a] or not name_tokens[a] <= words:
                        continue
                    if a in taught_pos and taught_pos[a] >= taught_pos.get(b, (99, 0.0)):
                        continue
                    if (a, b) not in candidates:
                        ev = next((m for m, cid in resolved if cid == b and m.role == Role.teach), None)
                        candidates[(a, b)] = {"segments": set(), "importance": 1, "review": False,
                                              "evidence": ev.id if ev else None,
                                              "evidence_time": ev.time if ev else 0.0, "definition": True}
                    else:
                        candidates[(a, b)]["definition"] = True

        edges: dict[tuple[str, str], Edge] = {}
        log: list[dict] = []
        for (a, b), c in sorted(candidates.items()):
            support = max(len(c["segments"]), 1)
            score, why = base, ["base" if c["segments"] else "base (definition only)"]
            extra = min(support - 1, 2) * 0.10
            if extra:
                score += extra
                why.append(f"+{extra:.2f} support {support}")
            if c["importance"] >= 2:
                score += 0.10
                why.append("+0.10 importance")
            if c["review"]:
                score += 0.10
                why.append("+0.10 reviewed")
            if c.get("definition"):
                score += 0.05
                why.append("+0.05 in definition")
            score = round(min(score, 0.95), 2)
            kind = EdgeKind.prerequisite if by_id[a].taught else EdgeKind.external
            edges[(a, b)] = Edge(prereq=a, target=b, probability=score, evidence_mention_id=c["evidence"],
                                 kind=kind, support=support, reason=", ".join(why))
            log.append({"prereq": a, "target": b, "probability": score, "support": support,
                        "kind": kind.value, "reason": ", ".join(why)})
        ctx.save("candidates", log)

        pruned: list[dict] = []

        def drop(key, reason):
            e = edges.pop(key)
            pruned.append({"prereq": e.prereq, "target": e.target, "probability": e.probability, "reason": reason})

        for key in [k for k, e in edges.items() if e.probability < min_p]:
            drop(key, f"below min_probability {min_p}")

        # transitive reduction over two-step paths
        out_of: dict[str, set[str]] = defaultdict(set)
        for a, b in edges:
            out_of[a].add(b)
        for (a, c_) in sorted(edges):
            if (a, c_) not in edges:
                continue
            via = [b for b in out_of[a] if b != c_ and (b, c_) in edges]
            for b in via:
                if (a, b) in edges and (b, c_) in edges:
                    weakest = min(edges[(a, b)].probability, edges[(b, c_)].probability)
                    if edges[(a, c_)].probability < weakest + margin:
                        drop((a, c_), f"implied by {a} -> {b} -> {c_}")
                        out_of[a].discard(c_)
                        break

        def rank(e: Edge):
            a, b = e.prereq, e.target
            gap = (taught_pos[b][0] - taught_pos[a][0]) if a in taught_pos and b in taught_pos else 99
            return (-e.probability, -e.support, gap, a, b)

        incoming: dict[str, list[Edge]] = defaultdict(list)
        for e in edges.values():
            incoming[e.target].append(e)
        for b, es in incoming.items():
            for e in sorted(es, key=rank)[max_in:]:
                drop((e.prereq, e.target), f"more than max_prereqs {max_in} for {b}")
        outgoing: dict[str, list[Edge]] = defaultdict(list)
        for e in edges.values():
            outgoing[e.prereq].append(e)
        for a, es in outgoing.items():
            for e in sorted(es, key=rank)[max_out:]:
                drop((e.prereq, e.target), f"more than max_dependents {max_out} for {a}")

        ctx.save("skipped", skipped)
        ctx.save("pruned", pruned)
        out = [edges[k] for k in sorted(edges)]
        kinds = {k.value: sum(1 for e in out if e.kind == k) for k in EdgeKind}
        ctx.info(f"{len(candidates)} candidates ({len(skipped)} mentions skipped: co-taught or forward), "
                 f"{len(pruned)} pruned, {len(out)} edges {kinds}")
        return out
