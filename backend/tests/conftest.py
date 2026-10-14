import pytest
from modules.compiler import compile_playlist

DEV = "configs/pipeline.dev.yaml"
FIXTURE = "fixtures/playlists/tiny_ds.json"


@pytest.fixture(autouse=True)
def no_lab_api(monkeypatch):
    """Tests never reach the real lab GPU API, whatever backend/.env says. Tests of the
    remote path set GPU_API_URL and an httpx.MockTransport themselves."""
    monkeypatch.setenv("GPU_API_URL", "")
    monkeypatch.setenv("GPU_API_KEY", "")


@pytest.fixture(scope="session")
def tiny_graph(tmp_path_factory):
    return compile_playlist(DEV, FIXTURE, tmp_path_factory.mktemp("run"))


class ScriptedBackend:
    """Stands in for the LLM: `answer(user_prompt)` gives the reply. Records prompts."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def chat(self, system, user, max_new_tokens=1024):
        self.prompts.append(user)
        return self.answer(user)


@pytest.fixture
def scripted_llm(monkeypatch, tmp_path):
    """Register backend "scripted" for this test. Call it with the answer function;
    it returns the backend so a test can inspect the prompts."""
    from modules.compiler import llm
    monkeypatch.setattr(llm, "_LOADED", {})
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    made = {}

    def install(answer):
        made["backend"] = ScriptedBackend(answer)
        monkeypatch.setitem(llm.BACKENDS, "scripted", lambda **_: made["backend"])
        return made["backend"]
    return install
