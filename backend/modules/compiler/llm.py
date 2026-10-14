"""The one LLM client every stage uses.

The LLM is never run on this machine: it is always reached over the network. `backend`
picks which service: "remote" is the lab GPU API (Qwen3-8B, see gpu_api.py). Stages call
get_client(ctx.params) and ask_json(...), never a backend, so switching is a config change.
Another service (a paid API, say) is one new class with a chat() method, added to BACKENDS.

Replies are cached under cache/llm/ keyed by a hash of (model, prompt, length cap), so
rerunning a stage with an unchanged prompt costs nothing; any prompt edit misses the cache.
Qwen3 thinks before answering unless told not to: "/no_think" is appended to the user
message, and any <think>...</think> block is removed before the reply is parsed.

Stage params read here:
    backend          remote                           (default remote)
    model            the service's model key          (default qwen3-8b)
    max_new_tokens   reply length cap, for services that take one   (default 1024)
    timeout          seconds per call                 (default GPU_API_TIMEOUT or 300)
    cache            reuse cached replies             (default true)
"""
from __future__ import annotations
import hashlib
import json
import re
import logging
import time
from typing import Callable, Protocol, TypeVar
from pydantic import BaseModel, ValidationError
from modules.compiler.gpu_api import GpuApi
from modules.compiler.models import CACHE_DIR, ModelSpec

log = logging.getLogger("coursegraph.llm")

SYSTEM = ("You annotate lecture transcripts for a course compiler. "
          "Reply with one JSON object and nothing else.")
DEFAULT_BACKEND = "remote"
DEFAULT_MODEL = {"remote": "qwen3-8b"}
NO_THINK = "\n/no_think"

T = TypeVar("T", bound=BaseModel)


class ChatBackend(Protocol):
    def chat(self, system: str, user: str, max_new_tokens: int = 1024) -> str: ...


class RemoteBackend:
    """Qwen on the lab GPU API. The first call makes the model the loaded one (unloading
    the other LLM, since the card holds one); if a chat fails because someone swapped
    the model in between, it reloads once and tries again."""

    def __init__(self, model: str, timeout: float | None = None, **_):
        self.api, self.model, self.ready = GpuApi(timeout=timeout), model, False

    def chat(self, system: str, user: str, max_new_tokens: int = 1024) -> str:
        if "qwen3" in self.model.lower():
            user += NO_THINK
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if not self.ready:
            self.api.ensure_llm(self.model)
            self.ready = True
        try:
            return self.api.chat(self.model, messages)
        except RuntimeError as e:
            if type(e) is not RuntimeError:        # GpuUnavailable: let the worker wait
                raise
            log.info("chat failed (%s); reloading %s once", e, self.model)
            self.api.ensure_llm(self.model)
            return self.api.chat(self.model, messages)


# tests register a recorded backend here; a paid API would be one more entry
BACKENDS: dict[str, Callable[..., ChatBackend]] = {
    "remote": RemoteBackend,
}


class LLMClient:
    """A stage's handle on a loaded model: its own reply length, cache switch and count."""

    def __init__(self, backend: ChatBackend, key: str, cache: bool = True,
                 max_new_tokens: int = 1024):
        self.backend, self.key, self.cache, self.max_new_tokens = backend, key, cache, max_new_tokens
        self.calls = 0          # backend calls, not cache hits

    def chat(self, system: str, user: str) -> str:
        path = None
        if self.cache:
            # the length cap is in the key: a reply cut short must not be reused at a higher cap
            digest = hashlib.sha256(json.dumps([self.key, self.max_new_tokens, system, user])
                                    .encode()).hexdigest()
            path = CACHE_DIR / "llm" / f"{digest[:32]}.json"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))["reply"]
        t0 = time.perf_counter()
        reply = self.backend.chat(system, user, max_new_tokens=self.max_new_tokens)
        self.calls += 1
        log.info("llm %s: %d prompt chars -> %d reply chars in %.1f s", self.key, len(user),
                 len(reply), time.perf_counter() - t0)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": self.key, "seconds": round(time.perf_counter() - t0, 1),
                                        "reply": reply}), encoding="utf-8")
        return reply


def llm_models(params: dict) -> list[ModelSpec]:
    """The model an LLM plug uses, for scripts/download_models.py. Nothing is downloaded
    for it: the script checks that the service offers the model."""
    backend = params.get("backend", DEFAULT_BACKEND)
    return [ModelSpec(backend, params.get("model", DEFAULT_MODEL.get(backend, "")))]


_LOADED: dict[tuple, ChatBackend] = {}
LOAD_OPTIONS = ("timeout",)


def get_client(params: dict) -> LLMClient:
    """A client for one stage. The backend behind it is made once per process and shared
    by extract and label_roles, even when their other settings (reply length, cache)
    differ, so the lab is asked to load the model once."""
    backend = params.get("backend", DEFAULT_BACKEND)
    if backend not in BACKENDS:
        raise ValueError(f"unknown LLM backend {backend!r}; choose from {sorted(BACKENDS)}")
    model = params.get("model", DEFAULT_MODEL.get(backend, ""))
    opts = {k: params[k] for k in LOAD_OPTIONS if k in params}
    key = (backend, model, tuple(sorted(opts.items())))
    if key not in _LOADED:
        _LOADED[key] = BACKENDS[backend](model=model, **opts)
    return LLMClient(_LOADED[key], f"{backend}:{model}", cache=bool(params.get("cache", True)),
                     max_new_tokens=int(params.get("max_new_tokens", 1024)))


def strip_think(text: str) -> str:
    """Qwen3's reasoning block, closed or cut off, is not part of the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return re.sub(r"^\s*<think>.*", "", text, flags=re.S) if "<think>" in text else text


def extract_json(text: str) -> str:
    """The JSON object in a reply, without a think block, code fences or chatter around it."""
    text = strip_think(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    return text[start:end + 1]


def _short(err: Exception) -> str:
    if isinstance(err, ValidationError):
        e = err.errors()[0]
        where = ".".join(str(p) for p in e["loc"])
        return f"{where}: {e['msg']}" if where else e["msg"]
    return str(err)


def ask_json(client: LLMClient, user: str, schema: type[T],
             log: Callable[[str], None] = print, what: str = "reply") -> T | None:
    """Ask for JSON matching `schema`. One retry that names the problem (greedy decoding
    would repeat the same reply to the same prompt), then None with a logged warning."""
    prompt = user
    for attempt in (1, 2):
        reply = client.chat(SYSTEM, prompt)
        try:
            return schema.model_validate_json(extract_json(reply))
        except (ValueError, ValidationError) as e:
            problem = _short(e)
            if attempt == 1:
                log(f"{what}: invalid JSON ({problem}); retrying once")
                prompt = (f"{user}\n\nYour previous reply was not valid ({problem}). "
                          "Reply again with only the JSON object described above.")
    log(f"WARNING {what}: invalid JSON twice ({problem}); skipped")
    return None
