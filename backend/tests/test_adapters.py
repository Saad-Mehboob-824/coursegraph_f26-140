"""The LLM, Whisper and embedding adapters, offline."""
import json
from pathlib import Path
import numpy as np
import pytest
from pydantic import BaseModel
from modules.compiler.adapters import llm
from modules.compiler.adapters.embeddings import HashingEmbedder, get_embedder
from modules.compiler.adapters.oracle import OracleBackend
from modules.compiler.adapters.whisper import FixtureWhisper, get_transcriber

RAW = sorted(Path("fixtures/llm/raw_replies").glob("*.json"))


class Reply(BaseModel):
    ok: bool


def test_json_is_found_inside_fences_chatter_and_think_blocks():
    assert llm.extract_json('Sure!\n```json\n{"ok": true}\n```') == '{"ok": true}'
    assert llm.extract_json('Here: {"ok": false} done') == '{"ok": false}'
    assert llm.extract_json('<think>hmm</think>{"ok": true}') == '{"ok": true}'
    assert json.loads(llm.extract_json('{"a": [1, 2,], "b": {"c": 1,},}')) == {"a": [1, 2], "b": {"c": 1}}
    with pytest.raises(ValueError):
        llm.extract_json("no json here")


@pytest.mark.parametrize("path", RAW, ids=[p.stem[:8] for p in RAW])
def test_every_recorded_qwen_reply_parses(path):
    reply = json.loads(path.read_text(encoding="utf-8"))["reply"]
    data = json.loads(llm.extract_json(reply))
    assert "mentions" in data or "labels" in data


def test_valid_reply_needs_no_retry(scripted_llm):
    backend = scripted_llm(lambda prompt: '{"ok": true}')
    client = llm.get_client({"backend": "scripted"})
    parsed, attempts = llm.ask_json(client, "q", Reply)
    assert parsed == Reply(ok=True) and len(backend.prompts) == 1
    assert attempts == [{"attempt": 1, "ok": True, "reply_chars": 12}]


def test_retries_name_the_problem_then_give_up(scripted_llm):
    backend = scripted_llm(lambda p: "I cannot answer that")
    log = []
    parsed, attempts = llm.ask_json(llm.get_client({"backend": "scripted", "retries": 2}), "q", Reply,
                                    log.append, "seg v1-s1")
    assert parsed is None and len(backend.prompts) == 3 and len(attempts) == 3
    assert "not valid (no JSON object in the reply)" in backend.prompts[1]
    assert log[-1].startswith("WARNING seg v1-s1")


def test_retry_fixes_a_field_error(scripted_llm):
    backend = scripted_llm(lambda p: '{"ok": true}' if "not valid" in p else '{"ok": "maybe"}')
    parsed, attempts = llm.ask_json(llm.get_client({"backend": "scripted"}), "q", Reply)
    assert parsed == Reply(ok=True) and [a["ok"] for a in attempts] == [False, True]
    assert "ok:" in backend.prompts[1]


def test_replies_are_cached_by_prompt_and_length_cap(scripted_llm):
    backend = scripted_llm(lambda p: '{"ok": true}')
    client = llm.get_client({"backend": "scripted"})
    client.chat("s", "same prompt")
    client.chat("s", "same prompt")
    assert len(backend.prompts) == 1 and client.cache_hits == 1
    llm.get_client({"backend": "scripted", "max_new_tokens": 16}).chat("s", "same prompt")
    assert len(backend.prompts) == 2
    llm.get_client({"backend": "scripted", "cache": False}).chat("s", "same prompt")
    assert len(backend.prompts) == 3


def test_record_then_replay_offline(scripted_llm, tmp_path):
    backend = scripted_llm(lambda p: '{"ok": true}')
    rec = tmp_path / "recorded"
    llm.get_client({"backend": "scripted", "model": "qwen3-8b", "record": str(rec), "cache": False}).chat(llm.SYSTEM, "hello")
    files = list(rec.glob("*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["user"] == "hello"
    replay = llm.get_client({"backend": "replay", "model": "qwen3-8b", "replay_dir": str(rec),
                             "strict": True, "cache": False})
    assert replay.chat(llm.SYSTEM, "hello") == '{"ok": true}'
    assert len(backend.prompts) == 1                      # answered from the recording
    with pytest.raises(RuntimeError, match="no recorded reply"):
        replay.chat(llm.SYSTEM, "never asked")


def test_replay_falls_back_to_the_oracle(tmp_path):
    client = llm.get_client({"backend": "replay", "replay_dir": str(tmp_path), "strict": False,
                             "fixture": "fixtures/courses/neso_linked_list/mentions.json", "cache": False})
    assert json.loads(client.chat(llm.SYSTEM, "TASK: extract\nVIDEO: none\nTranscript:\n")) == {"concepts": []}


def test_unknown_backend_is_named():
    with pytest.raises(ValueError, match="unknown LLM backend 'nope'"):
        llm.get_client({"backend": "nope"})


def test_llm_models_only_for_the_remote_backend():
    assert llm.llm_models({}) == [llm.ModelSpec("remote", "qwen3-8b")]
    assert llm.llm_models({"backend": "oracle"}) == []


def test_remote_backend_matches_v1_endpoints(monkeypatch):
    """The real adapter still talks to the lab API exactly as v1 did."""
    import httpx
    from modules.compiler import gpu_api
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get("x-api-key")))
        if request.url.path == "/api/status":
            return httpx.Response(200, json={"llm_loaded": "qwen3-8b"})
        body = json.loads(request.content)
        assert body["stream"] is False and body["messages"][1]["content"].endswith("/no_think")
        return httpx.Response(200, json={"model": "qwen3-8b", "role": "assistant", "content": '{"ok": true}'})

    monkeypatch.setenv("GPU_API_URL", "https://lab.example")
    monkeypatch.setenv("GPU_API_KEY", "k")
    monkeypatch.setattr(gpu_api, "TRANSPORT", httpx.MockTransport(handler))
    client = llm.get_client({"backend": "remote", "model": "qwen3-8b", "cache": False})
    assert client.chat("s", "u") == '{"ok": true}'
    assert seen == [("GET", "/api/status", "k"), ("POST", "/api/chat", "k")]


def test_oracle_answers_from_real_mentions():
    oracle = OracleBackend("fixtures/courses/neso_linked_list/mentions.json")
    m = oracle.mentions[0]
    prompt = (f"TASK: extract\nVIDEO: {m['video_id']}\nCHUNK: x\n\nTranscript:\n"
              f"[L1 0:00] Some words first.\n[L2 0:05] {m['quote']}\n")
    data = json.loads(oracle.chat(llm.SYSTEM, prompt))
    hit = next(c for c in data["concepts"] if c["name"] == m["concept"])
    assert hit["line"] == 2 and hit["role"] in ("teach", "use", "review", "forward")
    assert hit["canonical"] == hit["canonical"].lower()
    assert json.loads(oracle.chat(llm.SYSTEM, "TASK: same_concept\nA: copulas\nB: copula\n"))["relation"] == "same"
    assert json.loads(oracle.chat(llm.SYSTEM, "TASK: same_concept\nA: singly linked list\nB: linked list\n"))["relation"] == "specialisation"


def test_fixture_whisper_reads_recorded_transcripts(tmp_path):
    (tmp_path / "v9.json").write_text(json.dumps({"segments": [{"start": 0, "end": 2, "text": "hi"}]}))
    t = get_transcriber({"whisper": "fixture", "fixture_dir": str(tmp_path)})
    assert isinstance(t, FixtureWhisper)
    assert t.transcribe(None, "v9") == [{"start": 0, "end": 2, "text": "hi"}]
    with pytest.raises(FileNotFoundError):
        t.transcribe(None, "missing")
    with pytest.raises(ValueError):
        get_transcriber({"whisper": "fixture"})


def test_whisper_auto_is_local_when_the_lab_is_not_configured():
    assert "locally" in get_transcriber({"whisper": "auto"}).describe()


def test_hashing_embedder_separates_topics():
    e = get_embedder({"embedder": "hashing"})
    assert isinstance(e, HashingEmbedder)
    v = e.embed(["a linked list holds nodes with pointers", "linked lists and pointers and nodes",
                 "the copula joins marginal distributions"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert v[0] @ v[1] > v[0] @ v[2]
    with pytest.raises(ValueError):
        get_embedder({"embedder": "magic"})
