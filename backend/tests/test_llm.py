import pytest
from pydantic import BaseModel
from modules.compiler import ModelSpec, model_path, required_models
from modules.compiler import llm, models


class Reply(BaseModel):
    ok: bool


def test_json_is_found_inside_fences_and_chatter():
    assert llm.extract_json('Sure!\n```json\n{"ok": true}\n```') == '{"ok": true}'
    assert llm.extract_json('Here: {"ok": false} done') == '{"ok": false}'
    with pytest.raises(ValueError):
        llm.extract_json("no json here")


def test_valid_reply_needs_no_retry(scripted_llm):
    backend = scripted_llm(lambda prompt: '{"ok": true}')
    client = llm.get_client({"backend": "scripted"})
    assert llm.ask_json(client, "q", Reply) == Reply(ok=True)
    assert len(backend.prompts) == 1


def test_one_retry_names_the_problem(scripted_llm):
    backend = scripted_llm(lambda p: '{"ok": true}' if "not valid" in p else '{"ok": "maybe"}')
    log = []
    assert llm.ask_json(llm.get_client({"backend": "scripted"}), "q", Reply, log.append) == Reply(ok=True)
    assert len(backend.prompts) == 2 and "ok:" in backend.prompts[1]
    assert "retrying once" in log[0]


def test_invalid_twice_is_skipped_with_a_warning(scripted_llm):
    backend = scripted_llm(lambda p: "I cannot answer that")
    log = []
    assert llm.ask_json(llm.get_client({"backend": "scripted"}), "q", Reply, log.append, "seg v1-s1") is None
    assert len(backend.prompts) == 2 and log[-1].startswith("WARNING seg v1-s1")


def test_replies_are_cached_by_prompt(scripted_llm):
    backend = scripted_llm(lambda p: '{"ok": true}')
    client = llm.get_client({"backend": "scripted"})
    client.chat("s", "same prompt")
    client.chat("s", "same prompt")
    client.chat("s", "other prompt")
    assert len(backend.prompts) == 2
    llm.get_client({"backend": "scripted", "cache": False}).chat("s", "same prompt")
    assert len(backend.prompts) == 3


def test_stages_share_one_loaded_model(scripted_llm):
    scripted_llm(lambda p: "{}")
    a = llm.get_client({"backend": "scripted", "model": "m", "max_new_tokens": 768})
    b = llm.get_client({"backend": "scripted", "model": "m", "max_new_tokens": 256, "cache": False})
    assert a.backend is b.backend and (a.max_new_tokens, b.max_new_tokens) == (768, 256)


def test_reply_length_is_part_of_the_cache_key(scripted_llm):
    backend = scripted_llm(lambda p: '{"ok": true}')
    llm.get_client({"backend": "scripted", "max_new_tokens": 16}).chat("s", "q")
    llm.get_client({"backend": "scripted", "max_new_tokens": 512}).chat("s", "q")
    assert len(backend.prompts) == 2


def test_unknown_backend_is_named():
    with pytest.raises(ValueError, match="unknown LLM backend 'nope'"):
        llm.get_client({"backend": "nope"})


def test_llm_models_follow_the_backend():
    assert llm.llm_models({}) == [ModelSpec("remote", "qwen3-8b")]
    assert llm.llm_models({"backend": "remote"}) == [ModelSpec("remote", "qwen3-8b")]


def test_device_from_config_or_auto():
    assert models.pick_device("cuda") == "cuda"
    assert models.pick_device("auto") in ("cpu", "cuda")


def test_remote_config_downloads_only_the_local_models():
    assert required_models("configs/pipeline.remote.yaml") == [
        ModelSpec("whisper", "small"), ModelSpec("sentence", "all-MiniLM-L6-v2"),
        ModelSpec("remote", "qwen3-8b")]


def test_there_is_no_local_llm_backend():
    assert sorted(llm.BACKENDS) == ["remote"]
    with pytest.raises(ValueError, match="unknown LLM backend 'transformers'"):
        llm.get_client({"backend": "transformers"})


def test_sentence_model_short_name_maps_to_its_repo():
    assert ModelSpec("sentence", "all-MiniLM-L6-v2").repo == "sentence-transformers/all-MiniLM-L6-v2"


def test_offline_and_missing_says_how_to_fix(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(models, "HF_DIR", tmp_path / "hf")
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="download_models.py"):
        model_path(ModelSpec("sentence", "not-a-real-model-xyz"))
