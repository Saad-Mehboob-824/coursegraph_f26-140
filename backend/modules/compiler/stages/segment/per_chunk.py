"""Segment plug for development: one teaching segment per transcript chunk."""
from contracts import Segment
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.segment.sentences import kind_of


@register
class PerChunkSegmenter:
    name = "segment.per_chunk"
    needs = ("transcripts",)
    produces = "segments"

    def run(self, ctx: PipelineContext, transcripts):
        out = []
        for t in transcripts:
            for i, c in enumerate(t.chunks, start=1):
                out.append(Segment(id=f"{t.video_id}-s{i}", video_id=t.video_id, index=i,
                                   start=c.start, end=c.end, text=c.text, kind=kind_of(c.text),
                                   cut_reason="transcript chunk"))
        ctx.info(f"{len(out)} segments")
        return out
