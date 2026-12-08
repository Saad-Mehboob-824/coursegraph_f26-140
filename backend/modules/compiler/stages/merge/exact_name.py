"""v1's merge, kept for comparison: one concept per distinct name, first teach wins."""
from contracts import Concept, Role
from modules.compiler.normalise import slug
from modules.compiler.stage import PipelineContext, register


@register
class ExactNameMerge:
    name = "merge.exact_name"
    needs = ("mentions", "segments", "videos")
    produces = "concepts"

    def run(self, ctx: PipelineContext, mentions, segments, videos):
        position = {v.id: v.position for v in videos}
        video_of = {s.id: s.video_id for s in segments}
        by_name: dict[str, list] = {}
        for m in mentions:
            by_name.setdefault(m.concept_name.lower().strip(), []).append(m)
        concepts, ids = [], set()
        for name, ms in by_name.items():
            teach = [m for m in ms if m.role == Role.teach]
            cid = slug(name)
            if cid in ids:
                cid = f"{cid}_{len(ids)}"
            ids.add(cid)
            vid = video_of.get(teach[0].segment_id) if teach else None
            concepts.append(Concept(
                id=cid, name=name, taught=bool(teach),
                teaching_segment_id=teach[0].segment_id if teach else None,
                mention_count=len(ms), teach_count=len(teach), segment_count=len({m.segment_id for m in ms}),
                unit=(position.get(vid, -1) + 1) if vid else 0, video_id=vid,
                taught_at=teach[0].time if teach else None))
        hidden = [c.name for c in concepts if not c.taught]
        ctx.info(f"{len(concepts)} concepts; hidden prerequisites: {hidden}")
        return concepts
