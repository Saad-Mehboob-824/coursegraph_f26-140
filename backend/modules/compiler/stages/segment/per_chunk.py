"""Segment plug for development: one teaching segment per transcript chunk."""
from contracts import Segment, SegmentKind
from modules.compiler.stage import PipelineContext, register

RECAP_CUES = ("last time", "previously", "recap")
PREVIEW_CUES = ("next week", "next time", "later we will", "we will see later")


@register
class PerChunkSegmenter:
    name = "segment.per_chunk"
    needs = ("transcripts",)
    produces = "segments"

    def run(self, ctx: PipelineContext, transcripts):
        out = []
        for t in transcripts:
            for i, c in enumerate(t.chunks, start=1):
                low = c.text.lower()
                kind = (SegmentKind.recap if any(k in low for k in RECAP_CUES)
                        else SegmentKind.preview if any(k in low for k in PREVIEW_CUES)
                        else SegmentKind.lecture)
                out.append(Segment(id=f"{t.video_id}-s{i}", video_id=t.video_id,
                                   start=c.start, end=c.end, text=c.text, kind=kind))
        ctx.info(f"{len(out)} segments")
        return out
