"""Extract plug for development: finds concept names from a fixed vocabulary in the chunk
lines, so the rest of the pipeline runs with no model at all. Produces the same mention
fields as extract.llm (canonical, line, time from the line) with role left to label_roles.
"""
import re
from contracts import Mention
from modules.compiler.normalise import canonical
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.extract.llm import time_in_line


@register
class VocabularyExtractor:
    name = "extract.vocabulary"
    needs = ("chunks",)
    produces = "mentions"

    def run(self, ctx: PipelineContext, chunks):
        vocab: list[str] = ctx.params.get("vocabulary", [])
        out = []
        seen = set()
        for chunk in chunks:
            for line in chunk.lines:
                for term in vocab:
                    for m in re.finditer(rf"\b{re.escape(term)}s?\b", line.text, flags=re.I):
                        key = (chunk.segment_id, canonical(term), line.n, chunk.index)
                        if key in seen:
                            continue
                        seen.add(key)
                        lo, hi = max(0, m.start() - 40), min(len(line.text), m.end() + 40)
                        out.append(Mention(id=f"m{len(out) + 1}", segment_id=chunk.segment_id,
                                           concept_name=term, quote=line.text[lo:hi].strip(),
                                           time=time_in_line(line, m.start()), canonical=canonical(term),
                                           chunk_id=chunk.id, line=line.n, source="vocabulary"))
        ctx.info(f"{len(out)} mentions")
        return out
