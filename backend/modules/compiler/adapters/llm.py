"""The one LLM client every stage uses, behind a thin adapter with offline modes.

The LLM is never run on this machine. `backend` picks the service:

    remote    the lab GPU API (Qwen3-8B, see gpu_api.py): v1's endpoints and .env settings,
              unchanged, so the pipeline runs as before once the lab PC is on
    replay    recorded replies from `replay_dir` (made by record: true on a real run); a
              prompt that was never recorded falls back to `fallback` (oracle by default)
              or raises when strict: true
    oracle    replies synthesised from a table of real v1 mentions (adapters/oracle.py);
              no model, deterministic, for tests and for running the pipeline offline
    scripted  a callable registered by tests

Stages call get_client(ctx.params) and ask_json(...), never a backend. Replies are cached
under cache/llm/ keyed by a hash of (model, prompt, length cap), as in v1. With
record: true (or record: <dir>) every reply from the backend is also written to the
record folder, so a real run can later be replayed offline.

Stage params read here:
    backend          remote | replay | oracle | scripted            (default remote)
    model            the service's model key                         (default qwen3-8b)
    max_new_tokens   reply length cap                                 (default 1024)
    timeout          seconds per call                                 (default GPU_API_TIMEOUT or 300)
    cache            reuse cached replies                             (default true)
    record           true, or a folder, to save every backend reply   (default false)
    replay_dir       folder of recorded replies                       (backend: replay)
    strict           replay only: fail on a prompt that was not recorded (default false)
    fixture          oracle: the mentions table                       (backend: oracle)
    retries          attempts after the first invalid reply           (default 2)
"""
from __future__ import annotations
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Protocol, TypeVar
from pydantic import BaseModel, ValidationError
from modules.compiler.gpu_api import GpuApi
from modules.compiler.models import CACHE_DIR, ROOT, ModelSpec

log = logging.getLogger("coursegraph.llm")

SYSTEM = ("You annotate lecture transcripts for a course compiler. "
          "Reply with one JSON object and nothing else.")
DEFAULT_BACKEND = "remote"
DEFAULT_MODEL = {"remote": "qwen3-8b", "replay": "qwen3-8b", "oracle": "oracle", "scripted": "scripted"}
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


def reply_digest(model: str, system: str, user: str) -> str:
    return hashlib.sha256(json.dumps([model, system, user]).encode()).hexdigest()[:32]


class ReplayBackend:
    """Recorded replies by prompt digest; unknown prompts go to the fallback backend."""

    def __init__(self, model: str, replay_dir: str | Path = "", fallback: ChatBackend | None = None,
                 strict: bool = False, **_):
        self.model = model
        self.dir = Path(replay_dir) if replay_dir else ROOT / "fixtures" / "recorded"
        self.fallback, self.strict = fallback, bool(strict)
        self.hits = self.misses = 0

    def chat(self, system: str, user: str, max_new_tokens: int = 1024) -> str:
        path = self.dir / f"{reply_digest(self.model, system, user)}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        self.misses += 1
        if self.fallback is not None and not self.strict:
            return self.fallback.chat(system, user, max_new_tokens)
        raise RuntimeError(f"replay: no recorded reply for this prompt in {self.dir} "
                           f"(digest {path.stem}); run with backend: remote and record: true first")


class ScriptedBackend:
    """Stands in for the LLM in tests: `answer(user_prompt)` gives the reply."""

    def __init__(self, answer: Callable[[str], str], **_):
        self.answer, self.prompts = answer, []

    def chat(self, system: str, user: str, max_new_tokens: int = 1024) -> str:
        self.prompts.append(user)
        return self.answer(user)


def _make_oracle(model: str, fixture: str = "", **_):
    from modules.compiler.adapters.oracle import OracleBackend
    return OracleBackend(fixture)


def _make_replay(model: str, **opts):
    fallback = None
    if opts.get("fixture"):
        fallback = _make_oracle(model, fixture=opts["fixture"])
    return ReplayBackend(model, replay_dir=opts.get("replay_dir", ""), fallback=fallback,
                         strict=opts.get("strict", False))


BACKENDS: dict[str, Callable[..., ChatBackend]] = {
    "remote": RemoteBackend,
    "replay": _make_replay,
    "oracle": _make_oracle,
}


class LLMClient:
    """A stage's handle on a loaded model: its own reply length, cache switch, recorder
    and call count."""

    def __init__(self, backend: ChatBackend, key: str, cache: bool = True,
                 max_new_tokens: int = 1024, record_dir: Path | None = None, retries: int = 2):
        self.backend, self.key, self.cache, self.max_new_tokens = backend, key, cache, max_new_tokens
        self.record_dir, self.retries = record_dir, retries
        self.calls = 0          # backend calls, not cache hits
        self.cache_hits = 0

    def chat(self, system: str, user: str) -> str:
        path = None
        if self.cache:
            # the length cap is in the key: a reply cut short must not be reused at a higher cap
            digest = hashlib.sha256(json.dumps([self.key, self.max_new_tokens, system, user])
                                    .encode()).hexdigest()
            path = CACHE_DIR / "llm" / f"{digest[:32]}.json"
            if path.exists():
                self.cache_hits += 1
                return json.loads(path.read_text(encoding="utf-8"))["reply"]
        t0 = time.perf_counter()
        reply = self.backend.chat(system, user, max_new_tokens=self.max_new_tokens)
        seconds = round(time.perf_counter() - t0, 1)
        self.calls += 1
        log.info("llm %s: %d prompt chars -> %d reply chars in %.1f s", self.key, len(user),
                 len(reply), seconds)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": self.key, "seconds": seconds, "reply": reply}),
                            encoding="utf-8")
        if self.record_dir:
            model = self.key.split(":", 1)[1] if ":" in self.key else self.key
            self.record_dir.mkdir(parents=True, exist_ok=True)
            rec = self.record_dir / f"{reply_digest(model, system, user)}.json"
            rec.write_text(json.dumps({"model": model, "system": system, "user": user,
                                       "reply": reply, "seconds": seconds}, indent=1,
                                      ensure_ascii=False), encoding="utf-8")
        return reply


def llm_models(params: dict) -> list[ModelSpec]:
    """The model an LLM plug uses, for scripts/download_models.py. Nothing is downloaded
    for it: the script checks that the service offers the model."""
    backend = params.get("backend", DEFAULT_BACKEND)
    if backend != "remote":
        return []
    return [ModelSpec("remote", params.get("model", DEFAULT_MODEL.get(backend, "")))]


_LOADED: dict[tuple, ChatBackend] = {}
LOAD_OPTIONS = ("timeout", "replay_dir", "strict", "fixture")


def get_client(params: dict) -> LLMClient:
    """A client for one stage. The backend behind it is made once per process and shared
    by every stage with the same backend, model and load options, so the lab is asked to
    load the model once."""
    backend = params.get("backend", DEFAULT_BACKEND)
    if backend not in BACKENDS:
        raise ValueError(f"unknown LLM backend {backend!r}; choose from {sorted(BACKENDS)}")
    model = params.get("model", DEFAULT_MODEL.get(backend, ""))
    opts = {k: params[k] for k in LOAD_OPTIONS if k in params}
    key = (backend, model, tuple(sorted(opts.items())))
    if key not in _LOADED:
        _LOADED[key] = BACKENDS[backend](model=model, **opts)
    record = params.get("record", False)
    record_dir = None
    if record:
        record_dir = Path(record) if isinstance(record, str) else ROOT / "fixtures" / "recorded"
    return LLMClient(_LOADED[key], f"{backend}:{model}", cache=bool(params.get("cache", True)),
                     max_new_tokens=int(params.get("max_new_tokens", 1024)), record_dir=record_dir,
                     retries=int(params.get("retries", 2)))


def strip_think(text: str) -> str:
    """Qwen3's reasoning block, closed or cut off, is not part of the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return re.sub(r"^\s*<think>.*", "", text, flags=re.S) if "<think>" in text else text


def extract_json(text: str) -> str:
    """The JSON object in a reply, without a think block, code fences or chatter around it.
    Trailing commas before a closing bracket (a common small-model slip) are removed."""
    text = strip_think(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the reply")
    body = text[start:end + 1]
    return re.sub(r",\s*([}\]])", r"\1", body)


def _short(err: Exception) -> str:
    if isinstance(err, ValidationError):
        e = err.errors()[0]
        where = ".".join(str(p) for p in e["loc"])
        return f"{where}: {e['msg']}" if where else e["msg"]
    return str(err)


def ask_json(client: LLMClient, user: str, schema: type[T],
             log: Callable[[str], None] = print, what: str = "reply",
             retries: int | None = None) -> tuple[T | None, list[dict]]:
    """Ask for JSON matching `schema`. Each retry names the problem (greedy decoding would
    repeat the same reply to the same prompt). Returns (parsed or None, attempts), where
    attempts records every reply's outcome for the stage's side artifact."""
    retries = client.retries if retries is None else retries
    prompt, attempts = user, []
    problem = ""
    for attempt in range(1, retries + 2):
        reply = client.chat(SYSTEM, prompt)
        try:
            parsed = schema.model_validate_json(extract_json(reply))
            attempts.append({"attempt": attempt, "ok": True, "reply_chars": len(reply)})
            return parsed, attempts
        except (ValueError, ValidationError) as e:
            problem = _short(e)
            attempts.append({"attempt": attempt, "ok": False, "error": problem, "reply_chars": len(reply),
                             "reply_head": reply[:200]})
            if attempt <= retries:
                log(f"{what}: invalid reply ({problem}); retry {attempt} of {retries}")
                # the attempt number keeps every retry prompt distinct, so the reply cache and a
                # greedy model do not just repeat the same wrong answer
                prompt = (f"{user}\n\nYour previous reply was not valid ({problem}). "
                          f"Reply again (attempt {attempt + 1}) with only the JSON object described above.")
    log(f"WARNING {what}: invalid reply {retries + 1} times ({problem}); skipped")
    return None, attempts
