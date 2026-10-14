"""The LLM returns every concept mention in a segment with its exact words and time.
Qwen3-8B on the lab GPU API (remote backend), never a local model;
the stage only talks to the LLM client, so the backend is a config change.

Each segment (in parts of at most `max_words` words, so prompts stay small) is shown
as timestamped lines with the prompt in prompt.txt. The reply must validate against
ExtractReply; one retry, then the part is skipped with a logged warning. Every quote
is then located in the segment text: the mention keeps the transcript's own words
and the time where they occur. A quote that is not in the transcript, or that does
not contain its concept, is dropped and logged.

Params: backend, model, device, dtype, max_new_tokens, cache (see llm.py),
max_words (400), max_segments (0 = all; for quick trials).
"""
from __future__ import annotations
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from pydantic import BaseModel, Field
from contracts import Mention, Segment
from modules.compiler import llm
from modules.compiler.stage import PipelineContext, register

PROMPT = Path(__file__).with_name("prompt.txt")
LINE_WORDS = 30                  # words per transcript line when there is no punctuation
VAGUE = {"thing", "things", "example", "problem", "data", "lecture", "course", "video",
         "question", "idea", "concept", "way", "stuff", "information"}


class MentionOut(BaseModel):
    concept: str = Field(min_length=2, max_length=80)
    quote: str = Field(min_length=3)
    time: float | None = None


class ExtractReply(BaseModel):
    mentions: list[MentionOut]


def parts_of(seg: Segment, max_words: int) -> list[tuple[int, int]]:
    """Character spans of the segment text, each at most max_words words, cut at
    sentence ends where possible."""
    words = list(re.finditer(r"\S+", seg.text))
    spans, first = [], 0
    while first < len(words):
        last = min(first + max_words, len(words)) - 1
        if last + 1 < len(words):
            for k in range(last, first + max_words // 2, -1):    # back up to a sentence end
                if re.search(r"[.!?][\"')\]]*$", words[k].group()):
                    last = k
                    break
        spans.append((words[first].start(), words[last].end()))
        first = last + 1
    return spans


def time_at(seg: Segment, offset: int) -> float:
    """Approximate time of a character in the segment text, assuming a steady pace."""
    return round(seg.start + (seg.end - seg.start) * offset / max(len(seg.text), 1), 1)


def timestamped(seg: Segment, span: tuple[int, int]) -> str:
    """The part as lines "[seconds] text", one sentence (or LINE_WORDS words) per line."""
    a, b = span
    text = seg.text[a:b]
    pieces = re.split(r"(?<=[.!?])\s+", text)
    if len(pieces) * LINE_WORDS < len(text.split()) / 2:            # barely punctuated
        w = text.split()
        pieces = [" ".join(w[i:i + LINE_WORDS]) for i in range(0, len(w), LINE_WORDS)]
    lines, pos = [], a
    for piece in pieces:
        at = seg.text.find(piece.split()[0], pos) if piece.split() else pos
        lines.append(f"[{time_at(seg, max(at, a))}] {piece}")
        pos = max(at, pos) + len(piece)
    return "\n".join(lines)


def _tokens(text: str):
    """(normalised word, start, end) for every word."""
    out = []
    for m in re.finditer(r"\S+", text):
        w = re.sub(r"^\W+|\W+$", "", m.group()).lower()
        if w:
            out.append((w, m.start(), m.end()))
    return out


def locate(quote: str, text: str, min_ratio: float = 0.8) -> tuple[int, int] | None:
    """Character span of the quote in the text: exact word match first, then the most
    similar run of words with at least min_ratio of them in common."""
    q = [w for w, *_ in _tokens(quote)]
    t = _tokens(text)
    if not q or len(q) > len(t):
        return None
    words = [w for w, *_ in t]
    n = len(q)
    for i in range(len(t) - n + 1):
        if words[i:i + n] == q:
            return t[i][1], t[i + n - 1][2]
    best, best_i = 0.0, None
    for i in range(len(t) - n + 1):
        r = SequenceMatcher(None, words[i:i + n], q, autojunk=False).ratio()
        if r > best:
            best, best_i = r, i
    if best_i is None or best < min_ratio:
        return None
    return t[best_i][1], t[best_i + n - 1][2]


def clean_concept(name: str) -> str:
    name = re.sub(r"\s+", " ", name.strip().strip(".,;:!?\"'").lower())
    return re.sub(r"^(the|a|an) ", "", name)


def names_concept(concept: str, quote: str) -> bool:
    """Some word of the concept (or its first four letters, for recursion/recursive)
    appears in the quote."""
    qwords = [w for w, *_ in _tokens(quote)]
    for c in (w for w, *_ in _tokens(concept)):
        if any(q == c or (len(c) >= 4 and q.startswith(c[:4])) for q in qwords):
            return True
    return False


@register
class LLMExtractor:
    name = "extract.llm"
    needs = ('segments',)
    produces = "mentions"

    @classmethod
    def models(cls, params):
        return llm.llm_models(params)

    def run(self, ctx: PipelineContext, segments):
        p = ctx.params
        client = llm.get_client(p)
        template = PROMPT.read_text(encoding="utf-8")
        max_words = int(p.get("max_words", 400))
        todo = segments[:int(p["max_segments"])] if int(p.get("max_segments", 0)) else segments
        out: list[Mention] = []
        seen: set[tuple] = set()
        dropped = skipped = 0
        for k, seg in enumerate(todo, start=1):
            ctx.progress(k - 1, len(todo), f"segment {k} of {len(todo)} ({seg.id})")
            t0, before = time.perf_counter(), len(out)
            for span in parts_of(seg, max_words):
                prompt = template.replace("{{transcript}}", timestamped(seg, span))
                reply = llm.ask_json(client, prompt, ExtractReply, ctx.info, what=f"extract {seg.id}")
                if reply is None:
                    skipped += 1
                    continue
                for m in reply.mentions:
                    concept = clean_concept(m.concept)
                    where = locate(m.quote, seg.text)
                    if not concept or concept in VAGUE or len(concept.split()) > 6:
                        continue
                    if where is None or not names_concept(concept, seg.text[where[0]:where[1]]):
                        dropped += 1
                        ctx.info(f"{seg.id}: dropped {concept!r}, quote not in the transcript "
                                 f"or not about it: {m.quote[:60]!r}")
                        continue
                    key = (seg.id, concept, where)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(Mention(id=f"m{len(out) + 1}", segment_id=seg.id, concept_name=concept,
                                       quote=seg.text[where[0]:where[1]], time=time_at(seg, where[0])))
            ctx.info(f"{seg.id}: {len(out) - before} mentions ({time.perf_counter() - t0:.1f} s)")
        ctx.info(f"{len(out)} mentions from {len(todo)} segments; {dropped} dropped, "
                 f"{skipped} parts skipped after invalid JSON; {client.calls} LLM calls")
        return out
