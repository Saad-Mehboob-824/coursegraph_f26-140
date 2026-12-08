"""Use an English caption track when the video has one, otherwise speech recognition on the
downloaded audio (only when the config allows audio download), then a second pass that
fixes near-miss spellings of the playlist's frequent technical terms (terms.py).

This is v1's plug with the model calls moved behind adapters/whisper.py: `whisper` picks
auto (lab GPU API, else local), remote, local or fixture (recorded transcripts, no audio).
Everything fetched or transcribed is cached in cache/videos/<video_id>/ as in v1, so a
rerun never fetches or transcribes twice, and the log says which path each video took.

Params:
    captions              try caption tracks first                     (default true)
    languages             caption languages, in order of preference   (default [en])
    accept_auto_captions  use auto-generated captions                 (default true)
    allow_audio_download  download audio for Whisper                  (default false)
    keep_audio            keep the audio after transcribing            (default false)
    whisper               auto | remote | local | fixture              (default auto)
    fixture_dir           folder of <video_id>.json for whisper: fixture
    model                 local Whisper size or repo                  (default small)
    device, compute_type  auto: cuda/float16 with a GPU, else cpu/int8
    beam_size             Whisper beam size                           (default 5)
    fix_terms             run the second pass                         (default true)
    term_min_count, term_min_len, term_max_rare, term_ratio, protected_terms,
    term_skip_english     never change a real English word            (default true)
"""
from __future__ import annotations
import html
import json
import os
import re
import time
from pathlib import Path
from contracts import Transcript, TranscriptChunk
from modules.compiler import gpu_api
from modules.compiler.adapters.whisper import DEFAULT_MODEL, LocalWhisper, RemoteWhisper, get_transcriber
from modules.compiler.models import CACHE_DIR, ModelSpec, pick_device
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.transcribe.terms import apply_corrections, find_corrections

# yt-dlp format choice: original-language audio at 48 kbps (m4a when there is one); when
# bitrates are unknown, the smallest original-language track, never a large one
AUDIO_FORMAT = ("bestaudio[ext=m4a][abr<=64][format_note*=original]/bestaudio[ext=m4a][abr<=64]"
                "/bestaudio[abr<=64][format_note*=original]/bestaudio[abr<=64]"
                "/worstaudio[format_note*=original]/worstaudio")
JS_RUNTIME = os.getenv("YTDLP_JS_RUNTIME", "node")
CAPTION_GAP_S = float(os.getenv("CAPTION_GAP_S", "2"))
_last_caption_request = [0.0]


class CaptionsUnavailable(Exception):
    """Captions could not be read right now (blocked, network); do not cache the miss."""


def fetch_captions(video_id: str, languages: list[str], accept_auto: bool) -> dict | None:
    """The best English caption track as {"kind", "language", "snippets"}, or None when
    the video has no usable track."""
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (CouldNotRetrieveTranscript, NoTranscriptFound,
                                                TranscriptsDisabled, VideoUnavailable)
    wait = _last_caption_request[0] + CAPTION_GAP_S - time.monotonic()
    if wait > 0:                       # pace requests: bursts get the IP blocked
        time.sleep(wait)
    _last_caption_request[0] = time.monotonic()
    try:
        listing = YouTubeTranscriptApi().list(video_id)
        try:
            track, kind = listing.find_manually_created_transcript(languages), "manual"
        except NoTranscriptFound:
            if not accept_auto:
                return None
            track, kind = listing.find_generated_transcript(languages), "auto"
        fetched = track.fetch()
    except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable):
        return None
    except CouldNotRetrieveTranscript as e:
        raise CaptionsUnavailable(f"{type(e).__name__}: {str(e).splitlines()[0]}") from None
    return {"kind": kind, "language": track.language_code,
            "snippets": [{"text": s["text"], "start": s["start"], "duration": s["duration"]}
                         for s in fetched.to_raw_data()]}


def download_audio(video_id: str, dest: Path) -> Path:
    """Original-language audio only, in the container YouTube serves (no ffmpeg needed;
    Whisper decodes it)."""
    import yt_dlp
    opts = {"format": AUDIO_FORMAT, "quiet": True, "noprogress": True,
            "js_runtimes": {JS_RUNTIME: {}}, "outtmpl": str(dest / "audio.%(ext)s")}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    return Path(ydl.prepare_filename(info))


def asr(audio: Path, model: str, device: str, compute_type: str, beam_size: int,
        language: str) -> list[dict]:
    """faster-whisper segments with start and end times, on this machine."""
    return LocalWhisper(model=model, device=device, compute_type=compute_type,
                        beam_size=beam_size).transcribe(audio, "", language)


def remote_asr(audio: Path) -> list[dict]:
    """Segments with start and end times from the lab GPU API."""
    return RemoteWhisper().transcribe(audio, "", "en")


def clean(text: str) -> str:
    text = html.unescape(html.unescape(text))          # auto captions are escaped twice
    text = re.sub(r"\[[^\]]*\]|>>|[♪♫]", " ", text)     # [Music], [Applause], speaker marks
    return re.sub(r"\s+", " ", text).strip()


def caption_chunks(snippets: list[dict]) -> list[TranscriptChunk]:
    """Auto captions overlap in time; each chunk ends where the next one starts."""
    out = []
    for i, s in enumerate(snippets):
        text = clean(s["text"])
        if not text:
            continue
        end = s["start"] + s["duration"]
        if i + 1 < len(snippets) and snippets[i + 1]["start"] > s["start"]:
            end = min(end, snippets[i + 1]["start"])
        out.append(TranscriptChunk(start=round(s["start"], 2), end=round(end, 2), text=text))
    return out


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


@register
class WhisperTranscribe:
    name = "transcribe.captions_then_whisper"
    needs = ("videos",)
    produces = "transcripts"

    @classmethod
    def models(cls, params):
        if str(params.get("whisper", "auto")) in ("fixture", "remote"):
            return []
        return [ModelSpec("whisper", params.get("model", DEFAULT_MODEL))]

    def run(self, ctx: PipelineContext, videos):
        p = ctx.params
        languages = list(p.get("languages", ["en"]))
        self.blocked: set[str] = set()               # caption request refused by YouTube
        self.download_failed: dict[str, str] = {}    # audio download refused or broken
        self.paths: dict[str, str] = {}              # video id -> how its transcript was made
        out: list[Transcript] = []
        for k, v in enumerate(videos, start=1):
            ctx.progress(k - 1, len(videos), f"video {k} of {len(videos)}: {v.title}")
            t = self._one(ctx, v.id, languages)
            if t is not None:
                out.append(t)
            elif v.id in self.download_failed:
                ctx.warn(f"{v.id}: audio download failed ({self.download_failed[v.id]}); skipped this time")
            elif v.id in self.blocked:
                ctx.warn(f"{v.id}: YouTube blocked the caption request; skipped this time")
            else:
                ctx.warn(f"{v.id}: no English captions and audio download is off; skipped")
        ctx.progress(len(videos), len(videos), f"{len(out)} of {len(videos)} videos transcribed")
        ctx.save("sources", self.paths)
        if not out and self.download_failed:
            raise RuntimeError(
                f"no transcripts: YouTube refused the audio download for {len(self.download_failed)} "
                f"of {len(videos)} videos (for example: {next(iter(self.download_failed.values()))}). "
                "Try again later: nothing was cached as missing.")
        if not out and self.blocked:
            raise RuntimeError(
                f"no transcripts: YouTube blocked caption requests from this machine's IP for "
                f"{len(self.blocked)} of {len(videos)} videos (IpBlocked); the rest have no English "
                "captions. Try again later: blocked videos were not cached as missing.")
        if not out:
            raise RuntimeError("no transcripts: no video has English captions; set "
                               "allow_audio_download: true for an openly licensed playlist")
        if p.get("fix_terms", True):
            out = self._fix_terms(ctx, out)
        return out

    def _one(self, ctx: PipelineContext, video_id: str, languages: list[str]) -> Transcript | None:
        p = ctx.params
        vdir = CACHE_DIR / "videos" / video_id
        mode = str(p.get("whisper", "auto"))
        if p.get("captions", True) and mode != "fixture":
            accept_auto = bool(p.get("accept_auto_captions", True))
            cap_file = vdir / ("captions.json" if accept_auto else "captions_manual.json")
            cap = _read(cap_file)
            if cap is None:
                try:
                    cap = fetch_captions(video_id, languages, accept_auto) or {"kind": None}
                    _write(cap_file, cap)
                except CaptionsUnavailable as e:
                    self.blocked.add(video_id)
                    ctx.warn(f"{video_id}: captions unavailable right now ({e})")
                    cap = {"kind": None}
            else:
                ctx.info(f"{video_id}: captions from cache")
            if cap["kind"]:
                chunks = caption_chunks(cap["snippets"])
                ctx.info(f"{video_id}: {cap['kind']} captions ({cap['language']}), {len(chunks)} chunks")
                self.paths[video_id] = f"{cap['kind']} captions"
                return Transcript(video_id=video_id, source="captions", chunks=chunks)

        model = str(p.get("model", DEFAULT_MODEL))
        remote_file = vdir / "asr_remote.json"
        local_file = vdir / f"asr_{re.sub(r'[^A-Za-z0-9_.-]', '_', model)}.json"
        cached = [] if mode == "fixture" else [
            f for f in ((remote_file,) if mode == "remote" else
                        (local_file,) if mode == "local" else (remote_file, local_file)) if f.exists()]
        if cached:
            segs = _read(cached[0])
            ctx.info(f"{video_id}: whisper transcript from cache ({cached[0].name})")
            self.paths[video_id] = f"cache {cached[0].name}"
        elif mode == "fixture":
            transcriber = get_transcriber(p)
            segs = transcriber.transcribe(None, video_id, languages[0])
            ctx.info(f"{video_id}: {transcriber.describe()}")
            self.paths[video_id] = transcriber.describe()
        else:
            if not p.get("allow_audio_download", False):
                return None
            # a finished download from an earlier run; never a partial one (.part, .ytdl)
            done = [f for f in sorted(vdir.glob("audio.*")) if f.suffix not in (".part", ".ytdl")]
            try:
                audio = done[0] if done else download_audio(video_id, vdir)
            except Exception as e:          # yt-dlp: HTTP 403, bot check, network
                self.download_failed[video_id] = str(e).replace("ERROR: ", "").splitlines()[0][:160]
                return None
            license_ = (_read(vdir / "meta.json") or {}).get("license", "unknown")
            segs = None
            if mode in ("auto", "remote") and gpu_api.configured():
                try:
                    segs = remote_asr(audio)
                    _write(remote_file, segs)
                    ctx.info(f"{video_id}: whisper on the lab GPU API (license: {license_})")
                    self.paths[video_id] = "whisper medium on the lab GPU API"
                except gpu_api.GpuUnavailable as e:
                    if mode == "remote":
                        raise
                    ctx.info(f"{video_id}: lab GPU API unreachable ({e}); local whisper instead")
                except RuntimeError as e:      # the lab answered with an error (HTTP 500)
                    if mode == "remote":
                        raise
                    ctx.warn(f"{video_id}: lab whisper failed ({e}); local whisper instead")
            elif mode == "remote":
                raise gpu_api.GpuUnavailable("whisper: remote needs GPU_API_URL in .env")
            if segs is None:
                device = pick_device(p.get("device", "auto"))
                compute = p.get("compute_type", "auto")
                if compute == "auto":
                    compute = "float16" if device == "cuda" else "int8"
                ctx.info(f"{video_id}: whisper {model} locally on {device}/{compute} (license: {license_})")
                segs = asr(audio, model, device, compute, int(p.get("beam_size", 5)), languages[0])
                _write(local_file, segs)
                self.paths[video_id] = f"whisper {model} locally on {device}/{compute}"
            if not p.get("keep_audio", False):     # only the transcript is used from here on
                Path(audio).unlink(missing_ok=True)
        chunks = [TranscriptChunk(start=round(float(s["start"]), 2), end=round(float(s["end"]), 2),
                                  text=clean(s["text"]))
                  for s in segs if clean(s["text"])]
        return Transcript(video_id=video_id, source="asr", chunks=chunks)

    def _fix_terms(self, ctx: PipelineContext, transcripts: list[Transcript]) -> list[Transcript]:
        p = ctx.params
        fixes = find_corrections(
            transcripts, min_count=int(p.get("term_min_count", 4)), min_len=int(p.get("term_min_len", 6)),
            max_rare=int(p.get("term_max_rare", 2)), ratio=float(p.get("term_ratio", 4.0)),
            protected=tuple(p.get("protected_terms", ())),
            skip_english=bool(p.get("term_skip_english", True)))
        fixed, log = apply_corrections(transcripts, fixes)
        for r in log:
            ctx.info(f"term fix {r['video_id']} @{r['time']:.0f}s: {r['from']} -> {r['to']}")
        ctx.info(f"{len(log)} term corrections ({len(fixes)} distinct spellings)")
        ctx.save("term_corrections", log)
        return fixed
