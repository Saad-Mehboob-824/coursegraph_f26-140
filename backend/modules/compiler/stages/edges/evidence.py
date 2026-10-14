"""Evidence edges: A -> B only when the segment that teaches B uses A.

This plug is close to the final logic; only the confidence values are placeholders
until the LLM check of both directions and calibration are in place.
"""
from contracts import Edge, Role
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.merge.exact_name import slug


@register
class EvidenceEdges:
    name = "edges.evidence"
    needs = ("mentions", "concepts")
    produces = "edges"

    def run(self, ctx: PipelineContext, mentions, concepts):
        base = float(ctx.params.get("base_probability", 0.6))
        teaching: dict[str, list[str]] = {}       # a segment can teach several concepts
        for c in concepts:
            if c.teaching_segment_id:
                teaching.setdefault(c.teaching_segment_id, []).append(c.id)
        edges: dict[tuple[str, str], Edge] = {}
        for m in mentions:
            if m.role != Role.use or m.segment_id not in teaching:
                continue
            a = slug(m.concept_name)
            for b in teaching[m.segment_id]:
                if a == b:
                    continue
                key = (a, b)
                if key in edges:      # more evidence, more confidence
                    e = edges[key]
                    edges[key] = e.model_copy(update={"probability": min(0.95, e.probability + 0.1)})
                else:
                    edges[key] = Edge(prereq=a, target=b, probability=base, evidence_mention_id=m.id)
        ctx.info(f"{len(edges)} evidence edges")
        return list(edges.values())
