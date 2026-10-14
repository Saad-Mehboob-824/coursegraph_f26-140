"""Ingest plug for development: reads a playlist fixture file instead of calling YouTube.

The real plug (ingest.youtube) will call the YouTube Data API for the video list.
"""
import json
from contracts import Video
from modules.compiler.stage import PipelineContext, register


@register
class FixtureIngest:
    name = "ingest.fixture"
    needs = ()
    produces = "videos"

    def run(self, ctx: PipelineContext):
        data = json.loads(ctx.playlist_path.read_text())
        ctx.info(f"playlist {data['playlist_id']}: {len(data['videos'])} videos")
        return [Video(id=v["id"], title=v["title"], position=i,
                      duration_s=v.get("duration_s", 0.0))
                for i, v in enumerate(data["videos"])]
