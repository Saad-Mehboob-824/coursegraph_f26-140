import pytest
from modules.compiler import compile_run

DEV = "configs/pipeline.dev.yaml"
TINY = "fixtures/playlists/tiny_ds.json"
FIXTURE = "configs/pipeline.fixture.yaml"
NESO = "fixtures/courses/neso_linked_list/playlist.json"


@pytest.fixture(autouse=True)
def no_lab_api(monkeypatch, tmp_path):
    """Tests never reach the real lab GPU API, whatever backend/.env says, and never
    read or write the real cache/ folder."""
    monkeypatch.setenv("GPU_API_URL", "")
    monkeypatch.setenv("GPU_API_KEY", "")
    from modules.compiler import models
    from modules.compiler.adapters import llm
    monkeypatch.setattr(models, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "_LOADED", {})


@pytest.fixture(scope="session")
def tiny_graph():
    """A fixed course graph for the engine tests (learner model, planner): the v1 compile of
    the hand-made course, stored in fixtures/graphs, so these tests do not move when the
    compiler changes."""
    from pathlib import Path
    from contracts import CourseGraph
    return CourseGraph.model_validate_json(Path("fixtures/graphs/tiny_ds_v1.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """Every artifact of the dev pipeline on the hand-made course."""
    return compile_run(DEV, TINY, tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="session")
def neso_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("neso")


@pytest.fixture(scope="session")
def neso_run(neso_dir):
    """Every artifact of the offline pipeline on the real Neso linked-list course."""
    return compile_run(FIXTURE, NESO, neso_dir)


class ScriptedBackend:
    """Stands in for the LLM: `answer(user_prompt)` gives the reply. Records prompts."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def chat(self, system, user, max_new_tokens=1024):
        self.prompts.append(user)
        return self.answer(user)


@pytest.fixture
def scripted_llm(monkeypatch):
    """Register backend "scripted" for this test. Call it with the answer function;
    it returns the backend so a test can inspect the prompts."""
    from modules.compiler.adapters import llm
    made = {}

    def install(answer):
        made["backend"] = ScriptedBackend(answer)
        llm._LOADED.clear()                  # a new script replaces the backend made before
        monkeypatch.setitem(llm.BACKENDS, "scripted", lambda **_: made["backend"])
        return made["backend"]
    return install
