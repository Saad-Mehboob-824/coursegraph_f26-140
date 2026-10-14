"""Merge plug for development: one concept per distinct name (case-insensitive).

Decides whether each concept is taught in the playlist and where.
"""
from contracts import Concept, Role
from modules.compiler.stage import PipelineContext, register


def slug(name: str) -> str:
    return name.lower().strip().replace(" ", "_")


@register
class ExactNameMerge:
    name = "merge.exact_name"
    needs = ("mentions",)
    produces = "concepts"

    def run(self, ctx: PipelineContext, mentions):
        by_name: dict[str, list] = {}
        for m in mentions:
            by_name.setdefault(slug(m.concept_name), []).append(m)
        concepts = []
        for cid, ms in by_name.items():
            teach = [m for m in ms if m.role == Role.teach]
            concepts.append(Concept(
                id=cid, name=ms[0].concept_name, taught=bool(teach),
                teaching_segment_id=teach[0].segment_id if teach else None))
        hidden = [c.name for c in concepts if not c.taught]
        ctx.info(f"{len(concepts)} concepts; hidden prerequisites: {hidden}")
        return concepts
