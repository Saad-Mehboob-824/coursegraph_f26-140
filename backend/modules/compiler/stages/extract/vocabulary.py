"""Extract plug for development: finds concept names from a fixed vocabulary.

Stands in for the LLM extractor so the rest of the pipeline can be built and tested.
Vocabulary comes from the stage params in the config file.
"""
import re
from contracts import Mention
from modules.compiler.stage import PipelineContext, register


@register
class VocabularyExtractor:
    name = "extract.vocabulary"
    needs = ("segments",)
    produces = "mentions"

    def run(self, ctx: PipelineContext, segments):
        vocab: list[str] = ctx.params.get("vocabulary", [])
        out, n = [], 0
        for s in segments:
            for term in vocab:
                for m in re.finditer(rf"\b{re.escape(term)}s?\b", s.text, flags=re.I):
                    n += 1
                    lo, hi = max(0, m.start() - 40), min(len(s.text), m.end() + 40)
                    out.append(Mention(id=f"m{n}", segment_id=s.id, concept_name=term,
                                       quote=s.text[lo:hi].strip(), time=s.start))
        ctx.info(f"{len(out)} mentions")
        return out
