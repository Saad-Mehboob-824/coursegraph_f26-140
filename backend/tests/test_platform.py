import json
import os
from pathlib import Path
Path("test_coursegraph.db").unlink(missing_ok=True)      # schema may have changed since
os.environ["DATABASE_URL"] = "sqlite:///./test_coursegraph.db"
os.environ["PIPELINE_CONFIG"] = "configs/pipeline.dev.yaml"     # never the real pipeline here
import httpx
import pytest
from fastapi.testclient import TestClient
from modules.platform.api.main import app
from modules.platform.db import Base, engine
from modules.platform.worker.run import work_once

FIXTURE = "fixtures/playlists/tiny_ds.json"
YT_URL = "https://www.youtube.com/playlist?list=PLtestDS0001"


@pytest.fixture(autouse=True)
def fresh_db(monkeypatch, tmp_path):
    """An empty database, and run folders in tmp_path: test jobs must never write into the
    real backend/runs/, where job numbers would collide with real compiles."""
    from modules.platform.worker import run as worker
    monkeypatch.setattr(worker, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))     # the API reads the same folder
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


@pytest.fixture
def c():
    return TestClient(app)


def drain():
    while work_once():
        pass


def test_submit_then_worker_compiles(c):
    r = c.post("/courses", json={"playlist": FIXTURE})
    assert r.status_code == 202 and r.json()["cached"] is False
    job_id = r.json()["job_id"]
    drain()
    job = c.get(f"/jobs/{job_id}").json()
    assert job["status"] == "ready" and job["title"].startswith("Tiny data structures")
    summary = job["graph_summary"]
    assert (summary["videos"], summary["segments"], summary["concepts"], summary["edges"]) == (3, 8, 5, 4)


def test_job_reports_the_plan_and_every_stage(c):
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    queued = c.get(f"/jobs/{job_id}").json()
    assert queued["status"] == "queued" and queued["stages"] == []
    assert queued["pipeline"][0] == "ingest.fixture" and len(queued["pipeline"]) == 11
    assert queued["config"] == "configs/pipeline.dev.yaml" and queued["meta"]["videos"] == 3
    drain()
    job = c.get(f"/jobs/{job_id}").json()
    assert job["progress"] == 1.0 and job["finished_at"]
    assert [st["name"] for st in job["stages"]] == job["pipeline"]
    assert all(st["status"] == "done" for st in job["stages"])
    assert any("candidates" in line for st in job["stages"] for line in st["log"])   # the edges stage


def test_same_playlist_is_never_compiled_twice(c):
    first = c.post("/courses", json={"playlist": FIXTURE}).json()
    again = c.post("/courses", json={"playlist": FIXTURE}).json()
    assert again["job_id"] == first["job_id"] and again["cached"] is True
    drain()
    after = c.post("/courses", json={"playlist": FIXTURE}).json()
    assert after == {"job_id": first["job_id"], "status": "ready", "cached": True}


def test_jobs_list_newest_first(c):
    c.post("/courses", json={"playlist": FIXTURE})
    jobs = c.get("/jobs").json()
    assert len(jobs) == 1 and jobs[0]["status"] == "queued" and jobs[0]["playlist_id"] == "tiny_ds"


def test_preview_of_a_fixture_playlist(c):
    p = c.get("/playlists/preview", params={"url": FIXTURE}).json()
    assert (p["playlist_id"], p["videos"], p["duration_s"]) == ("tiny_ds", 3, 1800)
    assert p["existing_job"] is None


@pytest.fixture
def youtube(monkeypatch, tmp_path):
    from modules.compiler.stages.ingest import youtube as yt

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        if name == "playlistItems":
            name += "_page2" if request.url.params.get("pageToken") else "_page1"
        return httpx.Response(200, json=json.loads(Path(f"fixtures/youtube/{name}.json").read_text()))
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
    monkeypatch.setattr(yt, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path / "cache")


def test_preview_of_a_youtube_playlist(c, youtube):
    p = c.get("/playlists/preview", params={"url": YT_URL}).json()
    assert p["title"] == "Data Structures (test playlist)" and p["channel"] == "Test Lectures"
    assert (p["videos"], p["duration_s"], p["with_captions"], p["skipped"]) == (3, 4373.0, 2, 1)
    assert [i["id"] for i in p["items"]] == ["arrAy000001", "linkedLst02", "stAcks00004"]


def test_submitting_a_youtube_playlist_stores_its_metadata(c, youtube):
    job_id = c.post("/courses", json={"playlist": YT_URL}).json()["job_id"]
    job = c.get(f"/jobs/{job_id}").json()
    assert job["playlist_id"] == "PLtestDS0001" and job["title"] == "Data Structures (test playlist)"
    assert job["meta"]["channel"] == "Test Lectures" and "items" not in job["meta"]


def test_a_link_that_is_not_a_playlist_is_refused(c):
    r = c.get("/playlists/preview", params={"url": "https://www.youtube.com/watch?v=abc"})
    assert r.status_code == 400 and "list=" in r.json()["detail"]
    assert c.post("/courses", json={"playlist": "hello"}).status_code == 400


def test_missing_job_is_404(c):
    assert c.get("/jobs/999").status_code == 404


def test_job_waits_for_the_gpu_then_retries(c, monkeypatch):
    from modules.compiler import GpuUnavailable
    from modules.platform.worker import run as worker
    real, calls = worker.compile_playlist, []

    def flaky(config, playlist, out, **kw):
        calls.append(out)
        if len(calls) == 1:
            raise GpuUnavailable("GET /api/status: HTTP 530 (lab PC or tunnel down)")
        return real(config, playlist, out, **kw)

    monkeypatch.setattr(worker, "compile_playlist", flaky)
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    monkeypatch.setattr(worker, "GPU_RETRY_SECONDS", 3600)
    drain()
    job = c.get(f"/jobs/{job_id}").json()
    assert job["status"] == "waiting_for_gpu" and "530" in job["error"] and job["retry_at"]
    assert not work_once()                                  # not due yet

    from datetime import datetime
    from modules.platform.db import CompileJob, SessionLocal
    with SessionLocal() as s:                               # the lab is back: make it due
        s.get(CompileJob, job_id).retry_at = datetime.utcnow()
        s.commit()
    drain()
    job = c.get(f"/jobs/{job_id}").json()
    assert job["status"] == "ready" and job["error"] is None and len(calls) == 2
    assert job["attempts"] == 2


def test_a_failed_job_can_be_retried(c, monkeypatch):
    from modules.platform.worker import run as worker
    real, calls = worker.compile_playlist, []

    def once_broken(config, playlist, out, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no transcripts: YouTube blocked caption requests")
        return real(config, playlist, out, **kw)

    monkeypatch.setattr(worker, "compile_playlist", once_broken)
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    drain()
    assert c.get(f"/jobs/{job_id}").json()["status"] == "failed"
    assert c.post(f"/jobs/{job_id}/retry").json()["status"] == "queued"
    drain()
    job = c.get(f"/jobs/{job_id}").json()
    assert job["status"] == "ready" and job["error"] is None and job["attempts"] == 2
    assert c.post(f"/jobs/{job_id}/retry").status_code == 409        # nothing to retry
    assert c.post("/jobs/999/retry").status_code == 404


def test_the_fixture_course_always_uses_the_dev_pipeline(c, monkeypatch):
    monkeypatch.setenv("PIPELINE_CONFIG", "configs/pipeline.remote.yaml")
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    assert c.get(f"/jobs/{job_id}").json()["config"] == "configs/pipeline.dev.yaml"


def test_a_job_left_running_by_a_stopped_worker_is_queued_again(c):
    from modules.platform.db import CompileJob, SessionLocal, requeue_orphans
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    with SessionLocal() as s:
        s.get(CompileJob, job_id).status = "running"           # worker died mid-job
        s.commit()
        assert requeue_orphans(s) == [job_id]
    assert c.get(f"/jobs/{job_id}").json()["status"] == "queued"
    drain()
    assert c.get(f"/jobs/{job_id}").json()["status"] == "ready"


def test_course_graph_after_compiling(c):
    job_id = c.post("/courses", json={"playlist": FIXTURE}).json()["job_id"]
    assert c.get(f"/courses/{job_id}/graph").status_code == 409          # not compiled yet
    drain()
    r = c.get(f"/courses/{job_id}/graph").json()
    assert r["course_id"] == job_id and r["title"].startswith("Tiny data structures")
    g = r["graph"]
    assert len(g["concepts"]) == 5 and len(g["edges"]) == 4 and len(g["segments"]) == 8
    ids = {m["id"] for m in r["mentions"]}
    assert all(e["evidence_mention_id"] in ids for e in g["edges"])      # every link has its quote
    assert all(m["role"] for m in r["mentions"])                         # the labelled mentions


def test_course_graph_of_a_missing_course_is_404(c):
    assert c.get("/courses/999/graph").status_code == 404
