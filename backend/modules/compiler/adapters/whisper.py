"""Speech recognition behind one interface, with an offline mode.

    remote   faster-whisper medium on the lab GPU API (v1's /api/transcribe, unchanged)
    local    faster-whisper on this machine (small, int8 on CPU), the v1 fallback
    fixture  recorded transcripts: <fixture_dir>/<video_id>.json, each a list of
             {"start", "end", "text"} segments as the lab API returns them
    auto     remote when GPU_API_URL is set and the lab answers, else local (v1's rule)

The stage calls get_transcriber(params).transcribe(audio_path, video_id, language) and
reads back a list of {"start", "end", "text"}; which path was used is in .describe().
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Protocol
from modules.compiler import gpu_api
from modules.compiler.models import ModelSpec, model_path, pick_device

DEFAULT_MODEL = "small"


class Transcriber(Protocol):
    def transcribe(self, audio: Path | None, video_id: str, language: str = "en") -> list[dict]: ...
    def describe(self) -> str: ...


class RemoteWhisper:
    def __init__(self, **_):
        self.api = gpu_api.GpuApi()

    def transcribe(self, audio, video_id, language="en"):
        if audio is None:
            raise gpu_api.GpuUnavailable("remote whisper needs an audio file")
        return self.api.transcribe(Path(audio), timestamps=True)["segments"]

    def describe(self):
        return "whisper medium on the lab GPU API"


_LOCAL: dict[tuple, object] = {}


class LocalWhisper:
    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", compute_type: str = "auto",
                 beam_size: int = 5, **_):
        self.model, self.beam_size = model, int(beam_size)
        self.device = pick_device(device)
        self.compute = compute_type if compute_type != "auto" else ("float16" if self.device == "cuda" else "int8")

    def transcribe(self, audio, video_id, language="en"):
        from faster_whisper import WhisperModel
        key = (self.model, self.device, self.compute)
        if key not in _LOCAL:
            _LOCAL[key] = WhisperModel(model_path(ModelSpec("whisper", self.model)), device=self.device,
                                       compute_type=self.compute)
        segments, _ = _LOCAL[key].transcribe(str(audio), language=language, beam_size=self.beam_size,
                                             vad_filter=True)
        return [{"start": s.start, "end": s.end, "text": s.text} for s in segments]

    def describe(self):
        return f"whisper {self.model} locally on {self.device}/{self.compute}"


class FixtureWhisper:
    """Recorded transcripts by video id. The audio is never read."""

    def __init__(self, fixture_dir: str | Path, **_):
        self.dir = Path(fixture_dir)

    def transcribe(self, audio, video_id, language="en"):
        path = self.dir / f"{video_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"fixture whisper: no recorded transcript {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["segments"] if isinstance(data, dict) else data

    def describe(self):
        return f"recorded transcript from {self.dir}"


def get_transcriber(params: dict) -> Transcriber:
    """The transcriber a stage asked for. `auto` resolves to remote when the lab API is
    configured; the stage falls back to local when the call raises GpuUnavailable."""
    mode = str(params.get("whisper", "auto"))
    if mode == "fixture":
        where = params.get("fixture_dir") or params.get("transcripts_dir")
        if not where:
            raise ValueError("whisper: fixture needs fixture_dir (folder of <video_id>.json)")
        return FixtureWhisper(where)
    if mode == "remote" or (mode == "auto" and gpu_api.configured()):
        return RemoteWhisper()
    if mode in ("local", "auto"):
        return LocalWhisper(model=params.get("model", DEFAULT_MODEL), device=params.get("device", "auto"),
                            compute_type=params.get("compute_type", "auto"),
                            beam_size=params.get("beam_size", 5))
    raise ValueError(f"unknown whisper mode {mode!r}; choose auto, remote, local or fixture")
