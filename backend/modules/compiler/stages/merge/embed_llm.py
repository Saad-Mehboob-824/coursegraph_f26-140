"""Candidate pairs from embedding similarity, confirmed by an LLM that compares the
segments teaching each concept, so 'heap' the structure and 'heap' the memory stay apart.

TODO (owner: M1): implement on the lab PC. Must return the same artifact type as the
dev plug for this step, so the two can be swapped in the config.
"""
from modules.compiler.stage import PipelineContext, register


@register
class EmbedLLMMerge:
    name = "merge.embed_plus_llm"
    needs = ('mentions',)
    produces = "concepts"
    todo = True

    def run(self, ctx: PipelineContext, **inputs):
        raise NotImplementedError("merge.embed_plus_llm is not written yet; use the dev plug in configs/pipeline.dev.yaml")
