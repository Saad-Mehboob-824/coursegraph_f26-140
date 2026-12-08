"""Turn each segment into what one LLM call sees: numbered, timestamped lines, in chunks of
at most `max_words` words that share `overlap_lines` lines with the previous chunk.

Lines follow the transcript's timing, not an estimate: the words of the segment are taken
from the transcript (with the per-word times of sentences.py), one sentence per line when
the transcript is punctuated, otherwise `line_words` words per line. A mention found on
a line therefore gets that line's start time, and a concept explained across a chunk
boundary is seen whole by one of the two chunks.

Params: max_words (250), overlap_lines (2), line_words (20), max_line_words (35).
"""
from __future__ import annotations
from contracts import Chunk, Line, Segment, Transcript
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.segment.sentences import END, is_punctuated, timed_words


def segment_lines(seg: Segment, words: list[tuple], punctuated: bool,
                  line_words: int, max_line_words: int) -> list[Line]:
    """The segment's words grouped into timed lines."""
    inside = [w for w in words if seg.start - 0.01 <= w[1] < seg.end - 0.01] or \
             [w for w in words if seg.start - 0.5 <= w[1] <= seg.end + 0.5]
    if not inside:                                   # a segment whose text is not in the transcript
        text_words = seg.text.split()
        span = max(seg.end - seg.start, 0.0)
        total = max(len(text_words), 1)
        inside = [(w, seg.start + span * i / total, seg.start + span * (i + 1) / total, 0.0)
                  for i, w in enumerate(text_words)]
    lines, cur = [], []
    for i, wt in enumerate(inside):
        cur.append(wt)
        w = wt[0]
        if punctuated:
            nxt = inside[i + 1][0] if i + 1 < len(inside) else ""
            done = (END.search(w) and (not nxt or nxt[0].isupper() or nxt[0].isdigit())) \
                or len(cur) >= max_line_words
        else:
            done = len(cur) >= line_words
        if done or i + 1 == len(inside):
            lines.append(Line(n=len(lines) + 1, start=round(cur[0][1], 2), end=round(cur[-1][2], 2),
                              text=" ".join(x[0] for x in cur)))
            cur = []
    return lines


def chunk_lines(seg: Segment, lines: list[Line], max_words: int, overlap: int) -> list[Chunk]:
    chunks, start = [], 0
    while start < len(lines):
        words, end = 0, start
        while end < len(lines) and (words + len(lines[end].text.split()) <= max_words or end == start):
            words += len(lines[end].text.split())
            end += 1
        part = lines[start:end]
        shared = overlap if start > 0 else 0
        renumbered = [Line(n=k + 1, start=l.start, end=l.end, text=l.text) for k, l in enumerate(part)]
        chunks.append(Chunk(id=f"{seg.id}-c{len(chunks) + 1}", segment_id=seg.id, video_id=seg.video_id,
                            index=len(chunks) + 1, start=part[0].start, end=part[-1].end,
                            lines=renumbered, overlap_lines=shared))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return chunks


@register
class LineChunker:
    name = "chunk.lines"
    needs = ("segments", "transcripts")
    produces = "chunks"

    def run(self, ctx: PipelineContext, segments, transcripts):
        p = ctx.params
        max_words = int(p.get("max_words", 250))
        overlap = int(p.get("overlap_lines", 2))
        line_words, max_line = int(p.get("line_words", 20)), int(p.get("max_line_words", 35))
        by_video: dict[str, Transcript] = {t.video_id: t for t in transcripts}
        words_cache: dict[str, tuple[list, bool]] = {}
        out: list[Chunk] = []
        stats = {"segments": len(segments), "chunks": 0, "lines": 0, "multi_chunk_segments": 0}
        for k, seg in enumerate(segments, start=1):
            ctx.progress(k - 1, len(segments), f"segment {k} of {len(segments)}")
            if seg.video_id not in words_cache:
                t = by_video.get(seg.video_id)
                ws = timed_words(t) if t else []
                words_cache[seg.video_id] = (ws, is_punctuated(ws) if ws else True)
            words, punctuated = words_cache[seg.video_id]
            lines = segment_lines(seg, words, punctuated, line_words, max_line)
            chunks = chunk_lines(seg, lines, max_words, overlap)
            stats["lines"] += len(lines)
            stats["chunks"] += len(chunks)
            if len(chunks) > 1:
                stats["multi_chunk_segments"] += 1
            out.extend(chunks)
        ctx.save("stats", stats)
        ctx.info(f"{stats['chunks']} chunks from {stats['segments']} segments "
                 f"({stats['lines']} lines; {stats['multi_chunk_segments']} segments needed several chunks)")
        return out
