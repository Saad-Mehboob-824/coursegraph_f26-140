"""High-precision phrase rules that correct the LLM's role where the words are unambiguous.

A rule looks only at the line the quote came from (never the bare word "later", which v1
turned into "forward" everywhere):
- review: "last time", "last week", "last lecture", "in the previous video", "recall that",
  "as we saw", "we saw earlier", "remember that", "previously we"
- forward: "next time", "next week", "next lecture", "in the next video", "later in this
  course", "we will see ... later", "in a later video", "coming lectures"
A mention in a recap segment loses teach for review, in a preview segment for forward.
A mention with no role yet (extract.vocabulary) gets teach when its line defines it
("X is a", "we define X", "X means") and use otherwise.

Every change is written to the side artifact `label_roles.changes`.
Params: review_cues, forward_cues (regular expressions), segment_kinds (true).
"""
from __future__ import annotations
import re
from contracts import Role, SegmentKind
from modules.compiler.stage import PipelineContext, register

# the longer phrases come first, so the match names the most specific cue
REVIEW_CUES = (r"\bin the (previous|last) (video|lecture|part)\b", r"\blast (time|week|lecture|video|class|session)\b",
               r"\brecall (that|from|how|the)\b", r"\bas we (saw|discussed|learned|learnt)\b",
               r"\bwe (saw|discussed|learned|learnt|covered) (earlier|before|previously)\b",
               r"\bremember (that|from|how)\b", r"\bpreviously(,)? we\b", r"\bto recap\b",
               r"\bso far(,)? we have\b")
FORWARD_CUES = (r"\bin the (next|following|coming) (video|lecture|part|lesson)\b", r"\bnext (time|week|lecture|video|class|session)\b",
                r"\blater (in this|in the) (course|series|chapter)\b", r"\bwe (will|'ll|shall) (see|cover|discuss|look at|come to|study) (this|that|it|them|these)? ?(later|in a (later|future))\b",
                r"\bin a (later|future|subsequent) (video|lecture|lesson)\b", r"\b(coming|upcoming|future) (videos|lectures|lessons)\b",
                r"\bfor now(,)? (just )?(assume|take)\b")
TEACH_CUES = (r"\b{c} (is|are) (a|an|the|called)\b", r"\b(we|let's|let us) (define|call|introduce) .{{0,30}}\b{c}\b",
              r"\b{c} (means|refers to|stands for)\b", r"\b(definition|define) .{{0,20}}\b{c}\b",
              r"\b(what is|what are) (a |an |the )?{c}\b", r"\bcalled (a |an |the )?{c}\b")


def match_any(patterns, text: str) -> str | None:
    low = text.lower()
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            return m.group(0)
    return None


@register
class RuleRoles:
    name = "label_roles.rules"
    needs = ("mentions", "segments", "chunks")
    produces = "mentions"

    def run(self, ctx: PipelineContext, mentions, segments, chunks):
        p = ctx.params
        review = tuple(p.get("review_cues", REVIEW_CUES))
        forward = tuple(p.get("forward_cues", FORWARD_CUES))
        use_kinds = bool(p.get("segment_kinds", True))
        kind_of = {s.id: s.kind for s in segments}
        line_text = {(c.id, line.n): line.text for c in chunks for line in c.lines}
        out, changes = [], []
        for m in mentions:
            text = line_text.get((m.chunk_id, m.line), m.quote)
            role, source = m.role, m.role_source or ("llm" if m.role else "")
            hit = match_any(review, text)
            if hit:
                role, source = Role.review, f"rule:{hit}"
            else:
                hit = match_any(forward, text)
                if hit:
                    role, source = Role.forward, f"rule:{hit}"
            if role is None:                                  # extract.vocabulary leaves it open
                teach = match_any([t.format(c=re.escape(m.concept_name.lower()) + "s?") for t in TEACH_CUES], text)
                role, source = (Role.teach, f"rule:{teach}") if teach else (Role.use, "rule:default")
            if use_kinds and role == Role.teach:
                k = kind_of.get(m.segment_id)
                if k == SegmentKind.recap:
                    role, source = Role.review, "segment:recap"
                elif k == SegmentKind.preview:
                    role, source = Role.forward, "segment:preview"
            if role != m.role:
                changes.append({"mention": m.id, "concept": m.concept_name, "from": m.role.value if m.role else None,
                                "to": role.value, "by": source, "line": text[:120]})
            out.append(m.model_copy(update={"role": role, "role_source": source,
                                            "definition": m.definition if role == Role.teach else ""}))
        ctx.save("changes", changes)
        counts = {r.value: sum(1 for m in out if m.role == r) for r in Role}
        ctx.info(f"roles {counts}; {len(changes)} changed by rules")
        return out
