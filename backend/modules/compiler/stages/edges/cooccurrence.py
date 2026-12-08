"""v1's edge rule, kept for comparison: A -> B for every use of A in any segment that
teaches B, flat base probability, +0.1 per repeat, no direction check, no pruning."""
from contracts import Edge, Role
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.edges.resolve import alias_map, resolve


@register
class CooccurrenceEdges:
    name = "edges.cooccurrence"
    needs = ("mentions", "concepts", "segments", "videos")
    produces = "edges"

    def run(self, ctx: PipelineContext, mentions, concepts, segments, videos):
        base = float(ctx.params.get("base_probability", 0.6))
        amap = alias_map(concepts)
        teaching: dict[str, list[str]] = {}
        for c in concepts:
            if c.teaching_segment_id:
                teaching.setdefault(c.teaching_segment_id, []).append(c.id)
        edges: dict[tuple[str, str], Edge] = {}
        for m in mentions:
            if m.role != Role.use or m.segment_id not in teaching:
                continue
            a = resolve(m, amap)
            if not a:
                continue
            for b in teaching[m.segment_id]:
                if a == b:
                    continue
                key = (a, b)
                if key in edges:
                    e = edges[key]
                    edges[key] = e.model_copy(update={"probability": min(0.95, e.probability + 0.1),
                                                      "support": e.support + 1})
                else:
                    edges[key] = Edge(prereq=a, target=b, probability=base, evidence_mention_id=m.id,
                                      reason="co-occurrence (v1 rule)")
        ctx.info(f"{len(edges)} co-occurrence edges")
        return list(edges.values())
