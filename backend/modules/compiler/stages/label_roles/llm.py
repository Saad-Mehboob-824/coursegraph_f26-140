"""Optional second opinion on roles from the LLM, one call per segment (v1's plug on the
v1.1 adapter). extract.llm already labels roles with the context in front of it, so the
default configs do not run this; it stays available for a config that wants two passes.
Mentions whose role came from a rule (label_roles.rules) are not sent.

Params: backend, model, cache, record, retries (adapters/llm.py), batch (15).
"""
from __future__ import annotations
import time
from pathlib import Path
from pydantic import BaseModel, field_validator
from contracts import Role
from modules.compiler.adapters import llm
from modules.compiler.stage import PipelineContext, register

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "roles.txt"


class Label(BaseModel):
    n: int
    role: Role

    @field_validator("role", mode="before")
    @classmethod
    def lower_case(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


class RolesReply(BaseModel):
    labels: list[Label]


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
        text = {s.id: s.text for s in segments}
        by_segment: dict[str, list] = {}
        for m in mentions:
            if not m.role_source.startswith(("rule", "segment")):
                by_segment.setdefault(m.segment_id, []).append(m)
        roles: dict[str, Role] = {}
        changes = []
        client = llm.get_client(p) if by_segment else None
        for k, (seg_id, ms) in enumerate(by_segment.items(), start=1):
            ctx.progress(k - 1, len(by_segment), f"segment {k} of {len(by_segment)} ({seg_id})")
            t0 = time.perf_counter()
            for b in range(0, len(ms), size):
                batch = ms[b:b + size]
                listing = "\n".join(f'{i}. {m.concept_name}: "{m.quote.strip()}"'
                                    for i, m in enumerate(batch, start=1))
                prompt = (template.replace("{{segment_id}}", seg_id).replace("{{segment}}", text.get(seg_id, ""))
                          .replace("{{mentions}}", listing))
                reply, _ = llm.ask_json(client, prompt, RolesReply, ctx.info, what=f"roles {seg_id}")
                for label in (reply.labels if reply else []):
                    if 1 <= label.n <= len(batch):
                        roles.setdefault(batch[label.n - 1].id, label.role)
            ctx.info(f"{seg_id}: {len(ms)} mentions sent to the LLM ({time.perf_counter() - t0:.1f} s)")
        out = []
        for m in mentions:
            role = roles.get(m.id, m.role)
            if role != m.role:
                changes.append({"mention": m.id, "concept": m.concept_name,
                                "from": m.role.value if m.role else None, "to": role.value})
            out.append(m.model_copy(update={"role": role, "role_source": "llm2" if m.id in roles else m.role_source}))
        ctx.save("changes", changes)
        counts = {r.value: sum(1 for m in out if m.role == r) for r in Role}
        ctx.info(f"roles {counts}; {len(changes)} changed; {client.calls if client else 0} LLM calls")
        return out
