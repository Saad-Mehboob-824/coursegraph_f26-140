import json
from pathlib import Path
import httpx
import pytest
from contracts import Segment, Video
from modules.compiler import GpuUnavailable, gpu_api, llm
from modules.compiler.stage import PipelineContext, get_stage
from modules.compiler.stages.transcribe import whisper

FIX = Path("fixtures/gpu_api")
URL = "https://lab.example"


def recorded(name):
    return json.loads((FIX / f"{name}.json").read_text())


class FakeLab:
    """The lab API as recorded: one loaded LLM, the key in X-API-Key, real reply shapes."""

    def __init__(self, loaded="qwen2.5-7b", content=None):
        self.loaded, self.requests = loaded, []
        self.content = content or recorded("api_chat")["content"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.headers.get("content-type") == "application/json" else None
        self.requests.append((request.method, path, body))
        if request.headers.get("x-api-key") != "test-key":
            return httpx.Response(401, json=recorded("unauthorized"))
        status = {**recorded("api_status"), "llm_loaded": self.loaded}
        if path == "/api/status":
            return httpx.Response(200, json=status)
        if path == "/api/unload":
            self.loaded = None
            return httpx.Response(200, json={**status, "llm_loaded": None})
        if path == "/api/load":
            self.loaded = body["model"]
            return httpx.Response(200, json={**status, "llm_loaded": self.loaded})
        if path == "/api/chat":
            assert body["stream"] is False and body["model"] == self.loaded
            return httpx.Response(200, json={"model": self.loaded, "role": "assistant", "content": self.content})
        if path == "/api/transcribe":
            assert b'name="timestamps"' in request.content and b"true" in request.content
            return httpx.Response(200, json=recorded("api_transcribe"))
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("GPU_API_URL", URL)
    monkeypatch.setenv("GPU_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_LOADED", {})
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    fake = FakeLab()
    monkeypatch.setattr(gpu_api, "TRANSPORT", httpx.MockTransport(fake))
    return fake


def broken(monkeypatch, error=None, status=None):
    def handler(request):
        if error:
            raise error
        return httpx.Response(status, text="error code: 1033")
    monkeypatch.setenv("GPU_API_URL", URL)
    monkeypatch.setenv("GPU_API_KEY", "test-key")
    monkeypatch.setattr(gpu_api, "TRANSPORT", httpx.MockTransport(handler))


def test_only_one_llm_on_the_card_qwen2_5_is_unloaded_first(lab):
    gpu_api.GpuApi().ensure_llm("qwen3-8b")
    assert [(m, p, b) for m, p, b in lab.requests] == [
        ("GET", "/api/status", None),
        ("POST", "/api/unload", {"model": "qwen2.5-7b"}),
        ("POST", "/api/load", {"model": "qwen3-8b"})]


def test_nothing_reloads_when_the_model_is_already_loaded(lab):
    lab.loaded = "qwen3-8b"
    gpu_api.GpuApi().ensure_llm("qwen3-8b")
    assert [p for _, p, _ in lab.requests] == ["/api/status"]


def test_remote_chat_turns_thinking_off_and_returns_the_recorded_reply(lab):
    client = llm.get_client({"backend": "remote", "model": "qwen3-8b", "cache": False})
    reply = client.chat("system text", "user text")
    chat = next(b for _, p, b in lab.requests if p == "/api/chat")
    assert chat["messages"][0] == {"role": "system", "content": "system text"}
    assert chat["messages"][1]["content"].endswith("user text\n/no_think")
    assert json.loads(reply)["mentions"][0]["concept"] == "linked list"


def test_think_block_is_removed_before_json_parsing(lab):
    lab.content = '<think>\nThe user wants JSON.\n</think>\n\n{"ok": true}'
    from pydantic import BaseModel

    class Ok(BaseModel):
        ok: bool
    client = llm.get_client({"backend": "remote", "model": "qwen3-8b", "cache": False})
    assert llm.ask_json(client, "q", Ok)[0] == Ok(ok=True)        # (reply, attempts) since v1.1
    with pytest.raises(ValueError):
        llm.extract_json("<think>never closed, {\"ok\": 1")


def test_replies_are_cached_by_prompt_and_model(lab):
    a = llm.get_client({"backend": "remote", "model": "qwen3-8b"})
    a.chat("s", "same")
    a.chat("s", "same")
    assert sum(p == "/api/chat" for _, p, _ in lab.requests) == 1
    lab.loaded = "qwen2.5-7b"
    llm.get_client({"backend": "remote", "model": "qwen2.5-7b"}).chat("s", "same")
    assert sum(p == "/api/chat" for _, p, _ in lab.requests) == 2


@pytest.mark.parametrize("kind", ["connect", "timeout", "tunnel"])
def test_lab_off_raises_gpu_unavailable(monkeypatch, kind):
    if kind == "connect":
        broken(monkeypatch, error=httpx.ConnectError("no route to host"))
    elif kind == "timeout":
        broken(monkeypatch, error=httpx.ReadTimeout("read timed out"))
    else:
        broken(monkeypatch, status=530)                   # Cloudflare: tunnel has no connector
    with pytest.raises(GpuUnavailable):
        gpu_api.GpuApi().status()


def test_wrong_key_is_not_mistaken_for_the_lab_being_off(lab, monkeypatch):
    monkeypatch.setenv("GPU_API_KEY", "wrong")
    with pytest.raises(RuntimeError, match="GPU_API_KEY") as e:
        gpu_api.GpuApi().status()
    assert not isinstance(e.value, GpuUnavailable)


def test_extract_stage_stops_with_gpu_unavailable_instead_of_skipping(monkeypatch, tmp_path):
    broken(monkeypatch, error=httpx.ConnectError("down"))
    monkeypatch.setattr(llm, "_LOADED", {})
    from contracts import Chunk, Line
    chunk = Chunk(id="v1-s1-c1", segment_id="v1-s1", video_id="v1", index=1, start=0, end=60,
                  lines=[Line(n=1, start=0, end=60, text="A heap is a tree.")])
    ctx = PipelineContext(run_dir=tmp_path, params={"backend": "remote", "model": "qwen3-8b", "cache": False})
    with pytest.raises(GpuUnavailable):
        get_stage("extract.llm").run(ctx, chunks=[chunk])


@pytest.fixture
def no_captions(monkeypatch, tmp_path):
    monkeypatch.setattr(whisper, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(whisper, "fetch_captions", lambda *a: None)

    def download(video_id, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "audio.m4a").write_bytes(b"fake audio")
        return dest / "audio.m4a"
    monkeypatch.setattr(whisper, "download_audio", download)
    local = []
    monkeypatch.setattr(whisper, "asr", lambda *a: local.append(a) or [{"start": 0, "end": 2, "text": "local words"}])
    return local


def transcribe(tmp_path, **params):
    ctx = PipelineContext(run_dir=tmp_path, params={"allow_audio_download": True, "fix_terms": False, **params})
    out = get_stage("transcribe.captions_then_whisper").run(ctx, videos=[Video(id="vid00000001", title="t", position=0)])
    return out[0], ctx.log


def test_whisper_uses_the_lab_with_timestamps(lab, no_captions, tmp_path):
    t, log = transcribe(tmp_path)
    assert t.source == "asr" and t.chunks[1].text.startswith("Each node holds a value")
    assert (t.chunks[2].start, t.chunks[2].end) == (6.76, 8.26)
    assert not no_captions and any("lab GPU API" in line for line in log)
    again, _ = transcribe(tmp_path)                     # cached: nothing uploaded twice
    assert again == t and sum(p == "/api/transcribe" for _, p, _ in lab.requests) == 1


def test_whisper_falls_back_to_local_small_when_the_lab_is_off(monkeypatch, no_captions, tmp_path):
    broken(monkeypatch, error=httpx.ConnectError("down"))
    t, log = transcribe(tmp_path)
    assert t.chunks[0].text == "local words" and len(no_captions) == 1
    assert any("unreachable" in line and "local whisper" in line for line in log)
    assert no_captions[0][1] == "small"                 # (audio, model, device, ...)


def test_whisper_remote_only_mode_raises_when_the_lab_is_off(monkeypatch, no_captions, tmp_path):
    broken(monkeypatch, error=httpx.ConnectError("down"))
    with pytest.raises(GpuUnavailable):
        transcribe(tmp_path, whisper="remote")
