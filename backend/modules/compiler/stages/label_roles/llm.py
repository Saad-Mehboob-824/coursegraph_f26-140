"""Label each mention Teach, Use, Review or Forward: cue words first, then the LLM; later
the distilled ModernBERT-base verifier, falling back to the LLM when it is unsure.

1. Cue rules. The sentence of the segment that holds the mention (not the whole quote,
   which can run into the next sentence) is checked for cue words: "later", "next week",
   "next time" make it Forward; "last time", "recall" make it Review. These are the cases
   a small LLM gets wrong most often, and the rules are free.
2. LLM. The other mentions go, one call per segment (batches of at most `batch`), with
   the segment text and the numbered mentions in prompt.txt; one role per number. The
   reply must validate against RolesReply; one retry, then the batch is skipped with a
   logged warning and its mentions keep the role they had (none, after extract.llm).
   Numbers the reply leaves out are logged too.

Every mention's path (cue and the word, llm, or unlabelled) is logged and saved to
role_paths.json in the run folder.

Needs the segments as well as the mentions: whether a segment teaches or only uses a
concept depends on the text around the quote.

Params: backend, model, device, dtype, max_new_tokens, cache (see llm.py), batch (15),
cue_rules (true), forward_cues, review_cues.
"""
from __future__ import annotations
import json
import re
import time
from pathlib import Path
from pydantic import BaseModel, field_validator
from contracts import Role
from modules.compiler import llm
from modules.compiler.stage import PipelineContext, register

PROMPT = Path(__file__).with_name("prompt.txt")
FORWARD_CUES = ("later", "next week", "next time")
REVIEW_CUES = ("last time", "recall")


class Label(BaseModel):
    n: int
    role: Role

    @field_validator("role", mode="before")
    @classmethod
    def lower_case(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


class RolesReply(BaseModel):
    labels: list[Label]


def mention_sentence(mention, segment_text: str) -> str:
    """The sentence of the segment where the mention's concept appears inside its quote;
    the quote itself when it cannot be placed."""
    at = segment_text.find(mention.quote.strip())
    if at < 0:
        return mention.quote
    hit = re.search(re.escape(mention.concept_name), mention.quote, re.I)
    pos = at + (hit.start() if hit else 0)
    start = max(segment_text.rfind(c, 0, pos) for c in ".!?") + 1
    ends = [i for i in (segment_text.find(c, pos) for c in ".!?") if i >= 0]
    return segment_text[start:min(ends) + 1 if ends else len(segment_text)].strip()


def cue_role(sentence: str, forward=FORWARD_CUES, review=REVIEW_CUES) -> tuple[Role, str] | None:
    low = sentence.lower()
    for role, cues in ((Role.review, review), (Role.forward, forward)):
        for cue in cues:
            if re.search(rf"\b{re.escape(cue)}\b", low):
                return role, cue
    return None


@register
class LLMRoles:
    name = "label_roles.llm"
    needs = ("mentions", "segments")
    produces = "mentions"

    @classmethod
    def models(cls, params):
        return llm.llm_models(params)

    def run(self, ctx: PipelineContext, mentions, segments):
        p = ctx.params
        template = PROMPT.read_text(encoding="utf-8")
        size = int(p.get("batch", 15))
        forward = tuple(p.get("forward_cues", FORWARD_CUES))
        review = tuple(p.get("review_cues", REVIEW_CUES))
        text = {s.id: s.text for s in segments}
        roles: dict[str, Role] = {}
        paths: dict[str, str] = {}
        by_segment: dict[str, list] = {}
        for m in mentions:
            hit = cue_role(mention_sentence(m, text.get(m.segment_id, m.quote)), forward, review) \
                if p.get("cue_rules", True) else None
            if hit:
                roles[m.id], paths[m.id] = hit[0], f"cue '{hit[1]}'"
            else:
                by_segment.setdefault(m.segment_id, []).append(m)

        client = llm.get_client(p) if by_segment else None
        for k, (seg_id, ms) in enumerate(by_segment.items(), start=1):
            ctx.progress(k - 1, len(by_segment), f"segment {k} of {len(by_segment)} ({seg_id})")
            t0 = time.perf_counter()
            for b in range(0, len(ms), size):
                batch = ms[b:b + size]
                listing = "\n".join(f'{i}. {m.concept_name}: "{m.quote.strip()}"'
                                    for i, m in enumerate(batch, start=1))
                prompt = (template.replace("{{segment}}", text.get(seg_id, ""))
                          .replace("{{mentions}}", listing))
                reply = llm.ask_json(client, prompt, RolesReply, ctx.info, what=f"roles {seg_id}")
                got: dict[int, Role] = {}
                for label in (reply.labels if reply else []):
                    if 1 <= label.n <= len(batch):
                        got.setdefault(label.n, label.role)
                missing = [batch[i - 1].id for i in range(1, len(batch) + 1) if i not in got]
                if reply and missing:
                    ctx.info(f"WARNING roles {seg_id}: no role given for {missing}")
                for i, role in got.items():
                    roles[batch[i - 1].id], paths[batch[i - 1].id] = role, "llm"
            ctx.info(f"{seg_id}: {len(ms)} mentions sent to the LLM ({time.perf_counter() - t0:.1f} s)")

        out = []
        for m in mentions:
            role = roles.get(m.id, m.role)
            path = paths.get(m.id, "unlabelled")
            ctx.info(f"role {m.id} {m.segment_id} {m.concept_name!r}: "
                     f"{role.value if role else 'none'} by {path}")
            out.append(m.model_copy(update={"role": role}))
        if ctx.run_dir:
            (Path(ctx.run_dir) / "role_paths.json").write_text(json.dumps(
                {m.id: paths.get(m.id, "unlabelled") for m in mentions}, indent=1), encoding="utf-8")
        counts = {r.value: sum(1 for m in out if m.role == r) for r in Role}
        by_path = {k: sum(1 for m in mentions if paths.get(m.id, "unlabelled").startswith(k))
                   for k in ("cue", "llm", "unlabelled")}
        ctx.info(f"roles {counts}; by {by_path}; {client.calls if client else 0} LLM calls")
        return out
