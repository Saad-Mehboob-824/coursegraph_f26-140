"""Ingest a YouTube playlist with the YouTube Data API v3: the videos in playlist order,
with ids, titles and durations. Needs YOUTUBE_API_KEY (read from .env).

The playlist comes from the `playlist` param or from the job (`--playlist` on the
command line): a playlist URL or a bare playlist id. API replies are cached under
cache/, so a rerun makes no calls; set `refresh: true` to fetch the list again.
Private and deleted videos are skipped with a log line.

Params: playlist, max_videos (0 = all), refresh (default false).
"""
from __future__ import annotations
import json
import os
import re
import httpx
from contracts import Video
from modules.compiler.models import CACHE_DIR, ROOT
from modules.compiler.stage import PipelineContext, register

API = "https://www.googleapis.com/youtube/v3"
TRANSPORT: httpx.BaseTransport | None = None      # tests put an httpx.MockTransport here


def playlist_id_from(ref: str) -> str:
    """Playlist id from a URL or a bare id. Works on a URL that went through Path() on
    Windows too, since only the `list=` part matters."""
    m = re.search(r"[?&]list=([A-Za-z0-9_-]+)", ref)
    if m:
        return m.group(1)
    ref = ref.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{10,}", ref):
        return ref
    raise ValueError(f"not a YouTube playlist URL or id: {ref!r}")


def parse_duration(iso: str) -> float:
    """ISO 8601 duration as the API returns it ("PT1H2M3S", "PT45S", "P0D") in seconds."""
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?", iso or "")
    if not m:
        raise ValueError(f"unexpected duration {iso!r}")
    d, h, mi, s = (float(x) if x else 0.0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


def api_key() -> str:
    if not os.getenv("YOUTUBE_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY is not set; add it to .env (see .env.example)")
    return key


def _get(client: httpx.Client, endpoint: str, **params) -> dict:
    r = client.get(f"{API}/{endpoint}", params={**params, "key": api_key()})
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            msg = r.text[:200]
        raise RuntimeError(f"YouTube API {endpoint} failed ({r.status_code}): {msg}")
    return r.json()


def fetch_playlist(playlist_id: str) -> dict:
    """Playlist title and every available video in playlist order, straight from the API."""
    with httpx.Client(transport=TRANSPORT, timeout=30) as client:
        found = _get(client, "playlists", part="snippet", id=playlist_id).get("items", [])
        if not found:
            raise RuntimeError(f"playlist {playlist_id} not found (private, deleted or a typo)")
        ids, page = [], None
        while True:
            extra = {"pageToken": page} if page else {}
            data = _get(client, "playlistItems", part="contentDetails", playlistId=playlist_id,
                        maxResults=50, **extra)
            ids += [it["contentDetails"]["videoId"] for it in data.get("items", [])]
            page = data.get("nextPageToken")
            if not page:
                break
        meta = {}
        for i in range(0, len(ids), 50):
            data = _get(client, "videos", part="snippet,contentDetails,status",
                        id=",".join(ids[i:i + 50]))
            meta.update({v["id"]: v for v in data.get("items", [])})
    videos, skipped = [], []
    for vid in ids:
        v = meta.get(vid)           # private and deleted videos are missing from videos.list
        if v is None or v.get("status", {}).get("privacyStatus") == "private":
            skipped.append(vid)
            continue
        videos.append({
            "id": vid,
            "title": v["snippet"]["title"],
            "duration_s": parse_duration(v["contentDetails"]["duration"]),
            "has_captions": v["contentDetails"].get("caption") == "true",
            "license": v.get("status", {}).get("license", "youtube"),
            "language": v["snippet"].get("defaultAudioLanguage"),
        })
    return {"playlist_id": playlist_id, "title": found[0]["snippet"]["title"],
            "channel": found[0]["snippet"].get("channelTitle", ""),
            "videos": videos, "skipped": skipped}


def load_playlist(playlist_id: str, refresh: bool = False) -> tuple[dict, bool]:
    """The playlist from cache/, or from the API (then cached). Returns (data, from_cache)."""
    path = CACHE_DIR / "playlists" / f"{playlist_id}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8")), True
    data = fetch_playlist(playlist_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for v in data["videos"]:        # per-video metadata, for later stages
        vdir = CACHE_DIR / "videos" / v["id"]
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "meta.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    return data, False


def preview(ref: str, refresh: bool = False) -> dict:
    """What the add-course screen shows before compiling: title, channel, how many videos,
    how long, how many have captions. Uses the same cached API calls as the stage."""
    data, _ = load_playlist(playlist_id_from(ref), refresh)
    videos = data["videos"]
    return {"playlist_id": data["playlist_id"], "title": data["title"],
            "channel": data.get("channel", ""), "videos": len(videos),
            "duration_s": sum(v["duration_s"] for v in videos),
            "with_captions": sum(1 for v in videos if v.get("has_captions")),
            "skipped": len(data.get("skipped", [])),
            "items": [{k: v[k] for k in ("id", "title", "duration_s")} for v in videos]}


@register
class YouTubeIngest:
    name = "ingest.youtube"
    needs = ()
    produces = "videos"

    def run(self, ctx: PipelineContext):
        ref = ctx.params.get("playlist") or (str(ctx.playlist_path) if ctx.playlist_path else None)
        if not ref:
            raise ValueError("ingest.youtube needs a playlist: --playlist or the `playlist` param")
        playlist_id = playlist_id_from(str(ref))
        data, cached = load_playlist(playlist_id, bool(ctx.params.get("refresh", False)))
        ctx.progress(1, 1, data["title"])
        ctx.info(f"playlist {playlist_id} ({data['title']}): {len(data['videos'])} videos"
                 + (" from cache" if cached else ""))
        if data["skipped"]:
            ctx.info(f"skipped private or deleted videos: {data['skipped']}")
        videos = data["videos"]
        if int(ctx.params.get("max_videos", 0)):
            videos = videos[:int(ctx.params["max_videos"])]
            ctx.info(f"kept the first {len(videos)} (max_videos)")
        return [Video(id=v["id"], title=v["title"], position=i, duration_s=v["duration_s"])
                for i, v in enumerate(videos)]
