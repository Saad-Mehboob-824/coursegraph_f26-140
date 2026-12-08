"""Ingest plug for development and fixture courses: reads a playlist file instead of
calling YouTube.

The file holds playlist_id, title, channel and videos [{id, title, duration_s, source?,
url?, chunks?}]. Videos may carry their transcript chunks inline (the tiny_ds fixture) or
leave them to transcribe.fixture, which reads transcripts/<video_id>.json next to the file.
"""
import json
from contracts import Video
from modules.compiler.stage import PipelineContext, register


def read_playlist(ctx: PipelineContext) -> dict:
    path = ctx.playlist_path or ctx.params.get("playlist")
    if not path:
        raise ValueError("ingest.fixture needs a playlist file: --playlist or the `playlist` param")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@register
class FixtureIngest:
    name = "ingest.fixture"
    needs = ()
    produces = "videos"

    def run(self, ctx: PipelineContext):
        data = read_playlist(ctx)
        videos = [Video(id=v["id"], title=v["title"], position=i, duration_s=v.get("duration_s", 0.0),
                        source=v.get("source", "youtube"), url=v.get("url", ""))
                  for i, v in enumerate(data["videos"])]
        if int(ctx.params.get("max_videos", 0)):
            videos = videos[:int(ctx.params["max_videos"])]
        ctx.info(f"playlist {data['playlist_id']} ({data.get('title', '')}): {len(videos)} videos")
        return videos
