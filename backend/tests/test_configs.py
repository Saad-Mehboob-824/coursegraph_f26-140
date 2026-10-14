import pytest
from modules.compiler import ModelSpec, required_models
from modules.compiler.pipeline import load_config, stage_entries
from modules.compiler.stage import get_stage


@pytest.mark.parametrize("path", ["configs/pipeline.dev.yaml", "configs/pipeline.remote.yaml"])
def test_every_plug_is_ready_and_gets_its_inputs(path):
    made: set[str] = set()
    for name, _ in stage_entries(load_config(path)):
        stage = get_stage(name)
        assert not getattr(stage, "todo", False), f"{name} is still TODO"
        assert set(stage.needs) <= made, f"{name} needs {stage.needs}, only {made} exist"
        made.add(stage.produces)
    assert "graph" in made


def test_remote_config_uses_qwen3_on_the_lab_and_a_local_whisper_fallback():
    assert required_models("configs/pipeline.remote.yaml") == [
        ModelSpec("whisper", "small"), ModelSpec("sentence", "all-MiniLM-L6-v2"),
        ModelSpec("remote", "qwen3-8b")]


def test_no_config_runs_a_local_llm():
    from pathlib import Path
    for path in Path("configs").glob("*.yaml"):
        text = path.read_text().lower()
        assert "transformers" not in text and "ollama" not in text and "qwen2.5" not in text, path
