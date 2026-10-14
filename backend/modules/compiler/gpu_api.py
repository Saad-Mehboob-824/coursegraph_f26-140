"""Client for the lab GPU API ("Local LLM + Whisper API"), reached through the Cloudflare
tunnel. The lab PC (RTX 3080, 10 GB) runs Qwen2.5-7B-Instruct or Qwen3-8B (4-bit NF4, one
at a time) and faster-whisper medium. Replies recorded in fixtures/gpu_api/ show the shapes.

    GET  /api/config      {"auth_required", "llm_models", "whisper_size"}      (no key)
    GET  /api/status      {"llm_loaded", "whisper_loaded", "whisper_size", "gpu": {...}}
    POST /api/load        {"model": key} -> status          POST /api/unload  same
    POST /api/chat        {"model", "messages", "stream": false} -> {"model", "role", "content"}
    POST /api/transcribe  multipart file + timestamps -> {"text", "language", "segments"}

Settings come from .env: GPU_API_URL, GPU_API_KEY (sent as X-API-Key) and
GPU_API_TIMEOUT (seconds). The lab PC is only on while the team is in the lab, so a
connection failure, a timeout or a tunnel error raises GpuUnavailable: the worker parks
the job as waiting_for_gpu and retries later. Every call's duration is logged.
"""
from __future__ import annotations
import logging
import os
import time
from pathlib import Path
import httpx
from modules.compiler.models import ROOT

log = logging.getLogger("coursegraph.gpu_api")
TRANSPORT: httpx.BaseTransport | None = None      # tests put an httpx.MockTransport here
# 502-504 from the proxy, 520-530 from Cloudflare when the tunnel has no connector
UNREACHABLE_STATUS = {502, 503, 504} | set(range(520, 531))


class GpuUnavailable(RuntimeError):
    """The lab API cannot be reached right now; try again later."""


def _env(name: str, default: str = "") -> str:
    if name not in os.environ:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    return os.getenv(name, default)


def configured() -> bool:
    return bool(_env("GPU_API_URL"))


class GpuApi:
    def __init__(self, url: str | None = None, key: str | None = None, timeout: float | None = None):
        self.url = (url or _env("GPU_API_URL")).rstrip("/")
        if not self.url:
            raise GpuUnavailable("GPU_API_URL is not set in .env")
        self.key = key if key is not None else _env("GPU_API_KEY")
        self.timeout = float(timeout or _env("GPU_API_TIMEOUT", "300"))

    def _request(self, method: str, path: str, timeout: float | None = None, **kw) -> dict:
        t0 = time.perf_counter()
        headers = {"X-API-Key": self.key} if self.key else {}
        try:
            with httpx.Client(transport=TRANSPORT, timeout=timeout or self.timeout,
                              headers=headers) as client:
                r = client.request(method, f"{self.url}{path}", **kw)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            raise GpuUnavailable(f"{method} {path}: {type(e).__name__}: {e}") from None
        seconds = time.perf_counter() - t0
        log.info("gpu api %s %s -> %s in %.1f s", method, path, r.status_code, seconds)
        if r.status_code in UNREACHABLE_STATUS:
            raise GpuUnavailable(f"{method} {path}: HTTP {r.status_code} (lab PC or tunnel down)")
        if r.status_code == 401:
            raise RuntimeError("the GPU API rejected the key; check GPU_API_KEY in .env")
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            raise RuntimeError(f"GPU API {method} {path} failed ({r.status_code}): {detail}")
        return r.json()

    def config(self) -> dict:
        return self._request("GET", "/api/config")

    def status(self) -> dict:
        return self._request("GET", "/api/status")

    def load(self, model: str) -> dict:
        return self._request("POST", "/api/load", json={"model": model}, timeout=600)

    def unload(self, model: str) -> dict:
        return self._request("POST", "/api/unload", json={"model": model})

    def ensure_llm(self, model: str) -> None:
        """Make `model` the loaded LLM. The 10 GB card holds one, so unload the other first."""
        loaded = self.status().get("llm_loaded")
        if loaded == model:
            return
        if loaded:
            log.info("gpu api: unloading %s to make room for %s", loaded, model)
            self.unload(loaded)
        self.load(model)

    def chat(self, model: str, messages: list[dict]) -> str:
        reply = self._request("POST", "/api/chat",
                              json={"model": model, "messages": messages, "stream": False})
        return reply["content"]

    def transcribe(self, audio: Path, timestamps: bool = True) -> dict:
        with open(audio, "rb") as f:
            return self._request("POST", "/api/transcribe", timeout=max(self.timeout, 900),
                                 files={"file": (Path(audio).name, f)},
                                 data={"timestamps": str(timestamps).lower()})
