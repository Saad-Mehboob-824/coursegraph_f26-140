"""Transcribe plug for development: takes the timed text stored in the fixture."""
import json
from contracts import Transcript, TranscriptChunk
from modules.compiler.stage import PipelineContext, register


@register
class FixtureTranscripts:
    name = "transcribe.fixture"
    needs = ("videos",)
    produces = "transcripts"

    def run(self, ctx: PipelineContext, videos):
        # the playlist path is not available when rerunning one stage, so the
        # fixture path is also accepted as a stage parameter
        path = ctx.playlist_path or ctx.params["playlist"]
        data = {v["id"]: v for v in json.loads(open(path).read())["videos"]}
        return [Transcript(video_id=v.id, source="captions",
                           chunks=[TranscriptChunk(**c) for c in data[v.id]["chunks"]])
                for v in videos]
