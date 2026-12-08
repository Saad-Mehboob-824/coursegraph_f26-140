"""One LLM call per chunk returns every concept mention with its canonical name, kind,
role, importance, exact quote, line and (for teach) a definition.

The reply must validate against ExtractReply (strict: enums, lengths, no unknown fields
on a concept); invalid replies are retried `retries` times with the error named, then
the chunk is skipped with a warning. Every accepted concept is then checked against the
transcript: the quote must be found on its line (or, failing that, anywhere in the chunk,
with a lower confidence), it must name the concept, the name must not be vague, and a
mention already produced by the previous chunk's overlap is not produced twice. Everything
rejected is written to the side artifact `extract.rejected` with its reason, and every
attempt to `extract.attempts`.

Params: backend, model, max_new_tokens, cache, record, retries (see adapters/llm.py),
max_chunks (0 = all; for quick trials), vague (extra vague words).
"""
from __future__ import annotations
import time
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator
from contracts import Chunk, ConceptKind, Mention, Role
from modules.compiler.adapters import llm
from modules.compiler.normalise import canonical as canon, is_vague, tokens
from modules.compiler.stage import PipelineContext, register
from modules.compiler.textmatch import locate, names_concept

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "extract.txt"
VAGUE = {"thing", "things", "example", "examples", "problem", "problems", "data", "lecture",
         "course", "video", "question", "idea", "concept", "way", "stuff", "information", "value",
         "values", "function", "functions", "number", "numbers", "part", "case", "step", "steps",
         "result", "method", "point", "line", "code", "program", "slide", "presentation", "topic",
         "element", "elements", "item", "items", "input", "output", "process", "operation",
         "operations", "approach", "technique", "object", "objects", "structure", "type", "form"}


class ConceptOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=80)
    canonical: str = Field(min_length=2, max_length=80)
    kind: ConceptKind = ConceptKind.other
    role: Role
    importance: int = Field(ge=1, le=3)
    quote: str = Field(min_length=3, max_length=400)
    line: int = Field(ge=1)
    definition: str = Field(default="", max_length=400)

    @field_validator("role", "kind", mode="before")
    @classmethod
    def lower_case(cls, v):
        return v.strip().lower().replace(" ", "_") if isinstance(v, str) else v

    @field_validator("canonical", "name", mode="before")
    @classmethod
    def tidy(cls, v):
        return " ".join(v.split()) if isinstance(v, str) else v


class ExtractReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    concepts: list[ConceptOut] = Field(max_length=80)


def clock(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def render(chunk: Chunk) -> str:
    return "\n".join(f"[L{line.n} {clock(line.start)}] {line.text}" for line in chunk.lines)


def build_prompt(template: str, chunk: Chunk) -> str:
    return (template.replace("{{video_id}}", chunk.video_id).replace("{{chunk_id}}", chunk.id)
            .replace("{{transcript}}", render(chunk)))


def time_in_line(line, offset: int) -> float:
    span = max(line.end - line.start, 0.0)
    return round(line.start + span * offset / max(len(line.text), 1), 2)


def looks_like_identifier(name: str) -> bool:
    """ptr1, head2, temp_node: a variable name from the code on screen, not a concept."""
    words = tokens(name)
    return len(words) == 1 and any(ch.isdigit() for ch in words[0]) and any(ch.isalpha() for ch in words[0]) \
        and len(words[0]) <= 8 and not words[0].startswith(("c", "x", "k"))


def place_in_chunk(chunk: Chunk, quote: str, name: str, canonical: str):
    """Find a quote anywhere in the chunk, even across a line boundary. Returns
    (line, offset in that line, quote text, match ratio): the line is the one holding the
    concept's words when the quote spans two, else the first."""
    full = locate(quote, chunk.text)
    if full is None:
        return None
    a, b, ratio = full
    text = chunk.text[a:b]
    acc = 0
    candidates = []
    for line in chunk.lines:
        start, end = acc, acc + len(line.text)
        if start < b and a < end:                      # the line overlaps the quote
            candidates.append((line, max(a - start, 0), chunk.text[max(a, start):min(b, end)]))
        acc = end + 1
    if not candidates:
        return None
    for line, offset, part in candidates:
        if names_concept(name, part) or names_concept(canonical, part):
            return line, offset, text, ratio
    line, offset, _ = candidates[0]
    return line, offset, text, ratio


@register
class LLMExtractor:
    name = "extract.llm"
    needs = ("chunks",)
    produces = "mentions"

    @classmethod
    def models(cls, params):
        return llm.llm_models(params)

    def run(self, ctx: PipelineContext, chunks):
        p = ctx.params
        client = llm.get_client(p)
        template = PROMPT.read_text(encoding="utf-8")
        vague = VAGUE | {w.lower() for w in p.get("vague", [])}
        todo = chunks[:int(p["max_chunks"])] if int(p.get("max_chunks", 0)) else chunks
        out: list[Mention] = []
        rejected: list[dict] = []
        attempts: dict[str, list] = {}
        produced: dict[tuple, str] = {}       # (segment, canonical, absolute line time) -> mention id
        skipped = 0
        previous: Chunk | None = None
        for k, chunk in enumerate(todo, start=1):
            ctx.progress(k - 1, len(todo), f"chunk {k} of {len(todo)} ({chunk.id})")
            t0, before = time.perf_counter(), len(out)
            reply, tries = llm.ask_json(client, build_prompt(template, chunk), ExtractReply, ctx.info,
                                        what=f"extract {chunk.id}")
            attempts[chunk.id] = tries
            if reply is None:
                skipped += 1
                previous = chunk
                continue
            seen_here: set[tuple] = set()
            for c in reply.concepts:
                reason = None
                canonical = canon(c.canonical) or canon(c.name)
                if not canonical or is_vague(canonical, vague) or is_vague(c.name, vague):
                    reason = "vague or empty name"
                elif len(tokens(canonical)) > 5:
                    reason = "canonical name longer than five words"
                elif c.line > len(chunk.lines):
                    reason = f"line {c.line} is not in the chunk"
                if reason:
                    rejected.append({"chunk": chunk.id, "name": c.name, "quote": c.quote, "reason": reason})
                    continue
                if looks_like_identifier(c.name) or looks_like_identifier(canonical):
                    rejected.append({"chunk": chunk.id, "name": c.name, "quote": c.quote,
                                     "reason": "looks like a variable name, not a concept"})
                    continue
                line = chunk.lines[c.line - 1]
                hit = locate(c.quote, line.text)
                confidence, where_line, offset, quote = 1.0, line, 0, ""
                if hit is not None:
                    offset, quote = hit[0], line.text[hit[0]:hit[1]]
                    confidence = hit[2]
                else:                                      # wrong line, or a quote across two lines
                    placed = place_in_chunk(chunk, c.quote, c.name, canonical)
                    if placed is None:
                        rejected.append({"chunk": chunk.id, "name": c.name, "quote": c.quote,
                                         "reason": "quote not in the transcript"})
                        continue
                    where_line, offset, quote, ratio = placed
                    confidence = round(0.7 * ratio, 3)
                quote = quote.rstrip(".,;:!?")
                if not (names_concept(c.name, quote) or names_concept(canonical, quote)):
                    rejected.append({"chunk": chunk.id, "name": c.name, "quote": quote,
                                     "reason": "quote does not mention the concept"})
                    continue
                at = time_in_line(where_line, offset)
                key = (chunk.segment_id, canonical, round(at, 0))
                if key in seen_here:
                    continue
                seen_here.add(key)
                if previous is not None and previous.segment_id == chunk.segment_id and key in produced:
                    rejected.append({"chunk": chunk.id, "name": c.name, "quote": quote,
                                     "reason": f"already found by {previous.id} (overlap)"})
                    continue
                m = Mention(id=f"m{len(out) + 1}", segment_id=chunk.segment_id, concept_name=c.name,
                            quote=quote, time=at, role=c.role, confidence=confidence,
                            canonical=canonical, kind=c.kind, importance=c.importance,
                            definition=c.definition.strip() if c.role == Role.teach else "",
                            chunk_id=chunk.id, line=where_line.n, source="llm", role_source="llm")
                produced[key] = m.id
                out.append(m)
            ctx.info(f"{chunk.id}: {len(out) - before} mentions ({time.perf_counter() - t0:.1f} s)")
            previous = chunk
        ctx.save("attempts", attempts)
        ctx.save("rejected", rejected)
        ctx.info(f"{len(out)} mentions from {len(todo)} chunks; {len(rejected)} rejected, "
                 f"{skipped} chunks skipped after invalid replies; {client.calls} LLM calls, "
                 f"{client.cache_hits} cache hits")
        return out
