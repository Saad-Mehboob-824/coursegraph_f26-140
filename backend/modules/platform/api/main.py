"""FastAPI app. Routes stay thin: they load data, call a module's public interface,
and save the result. Run with: uvicorn modules.platform.api.main:app --reload

v1's routes are unchanged. New in v1.1: a course "bundle" (graph, mentions, layout,
report and chapters) for the map and the player, either for a compile job
(GET /courses/{id}/course) or for any finished run folder (GET /runs, GET /runs/{name}),
so a fixture run can be viewed without the database or the worker.
The learner engines are reachable through POST /responses (BKT update and remediation),
POST /placement/next (expected-information-gain placement) and POST /plan (study path).
"""
import json
import os
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import select
from contracts import CourseGraph, MasteryState, Response
import modules.compiler as compiler
import modules.learner_model as learner_model
import modules.planner as planner
from modules.platform.db import CompileJob, SessionLocal, init_db

app = FastAPI(title="CourseGraph API")
# the Vite dev server proxies /api to here; direct calls from it are allowed too
app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"],
                   allow_origins=os.getenv("FRONTEND_ORIGINS",
                                           "http://localhost:5173,http://127.0.0.1:5173").split(","))
init_db()


def runs_dir() -> Path:
    return Path(os.getenv("RUNS_DIR", "runs"))


def pipeline_config(ref: str = "") -> str:
    """The fixture course always compiles with the dev pipeline; real playlists with
    PIPELINE_CONFIG."""
    if ref.endswith(".json") and Path(ref).is_file():
        return os.getenv("FIXTURE_PIPELINE_CONFIG", "configs/pipeline.dev.yaml")
    return os.getenv("PIPELINE_CONFIG", "configs/pipeline.dev.yaml")


class SubmitPlaylist(BaseModel):
    playlist: str


@app.get("/health")
def health():
    return {"ok": True, "pipeline": pipeline_config()}


def describe_playlist(ref: str) -> dict:
    """Playlist id, title and size: from a fixture file in development, otherwise from
    the YouTube Data API (cached). Errors become HTTP errors the add-course screen shows."""
    path = Path(ref)
    try:
        if path.suffix == ".json" and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return {"playlist_id": data["playlist_id"], "title": data.get("title", data["playlist_id"]),
                    "channel": data.get("channel", "fixture"), "videos": len(data["videos"]),
                    "duration_s": sum(v.get("duration_s", 0) for v in data["videos"]),
                    "with_captions": len(data["videos"]), "skipped": 0,
                    "items": [{"id": v["id"], "title": v["title"], "duration_s": v.get("duration_s", 0)}
                              for v in data["videos"]]}
    except OSError:
        pass
    try:
        return compiler.preview_playlist(ref)
    except ValueError as e:
        raise HTTPException(400, f"That is not a playlist link. It should contain list=. ({e})")
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except httpx.HTTPError as e:
        raise HTTPException(503, f"YouTube could not be reached ({type(e).__name__})")


@app.get("/playlists/preview")
def playlist_preview(url: str):
    """What "Check The Playlist" shows, plus any job that already has this playlist."""
    meta = describe_playlist(url)
    with SessionLocal() as s:
        job = _existing_job(s, meta["playlist_id"])
        return {**meta, "existing_job": _job_summary(job) if job else None}


def _existing_job(s, playlist_id: str) -> CompileJob | None:
    """A compiled course, or a compile already under way, for this playlist."""
    q = (select(CompileJob).where(CompileJob.playlist_id == playlist_id,
                                  CompileJob.status.in_(["ready", "queued", "running", "waiting_for_gpu"]))
         .order_by(CompileJob.id.desc()))
    jobs = s.scalars(q).all()
    return next((j for j in jobs if j.status == "ready"), jobs[0] if jobs else None)


@app.post("/courses", status_code=202)
def submit_playlist(body: SubmitPlaylist):
    """Queue a compile, unless the playlist is already compiled or compiling: then the
    existing job is returned and nothing is compiled twice."""
    meta = describe_playlist(body.playlist)
    with SessionLocal() as s:
        existing = _existing_job(s, meta["playlist_id"])
        if existing:
            return {"job_id": existing.id, "status": existing.status, "cached": True}
        job = CompileJob(playlist=body.playlist, playlist_id=meta["playlist_id"], title=meta["title"],
                         meta={k: v for k, v in meta.items() if k != "items"},
                         config=pipeline_config(body.playlist))
        s.add(job)
        s.commit()
        return {"job_id": job.id, "status": job.status, "cached": False}


def _job_summary(job: CompileJob) -> dict:
    return {"job_id": job.id, "status": job.status, "title": job.title or job.playlist,
            "playlist_id": job.playlist_id, "progress": job.progress, "stage": job.stage}


@app.get("/jobs")
def list_jobs(limit: int = 20):
    with SessionLocal() as s:
        jobs = s.scalars(select(CompileJob).order_by(CompileJob.id.desc()).limit(limit)).all()
        return [_job_summary(j) for j in jobs]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _last(run_dir: Path, key: str):
    found = sorted(run_dir.glob(f"[0-9][0-9]_{key}.json"))
    return _read_json(found[-1]) if found else None


def chapters_of(graph: dict) -> list[dict]:
    """One chapter per video with its segments, each naming the concepts it teaches."""
    taught_in: dict[str, list[dict]] = {}
    for c in graph["concepts"]:
        if c.get("teaching_segment_id"):
            taught_in.setdefault(c["teaching_segment_id"], []).append(
                {"id": c["id"], "name": c["name"], "at": c.get("taught_at"), "importance": c.get("importance", 1)})
    out = []
    for v in sorted(graph["videos"], key=lambda v: v["position"]):
        segs = [s for s in graph["segments"] if s["video_id"] == v["id"]]
        segs.sort(key=lambda s: s["start"])
        out.append({"video": v, "segments": [
            {"id": s["id"], "start": s["start"], "end": s["end"], "kind": s.get("kind", "lecture"),
             "title": s.get("title") or "", "index": s.get("index", i + 1),
             "concepts": sorted(taught_in.get(s["id"], []), key=lambda c: (-c["importance"], c["at"] or 0))}
            for i, s in enumerate(segs)]})
    return out


def bundle(course_id: str, title: str, meta: dict, graph: dict, run_dir: Path | None) -> dict:
    mentions = layout = report = None
    if run_dir and run_dir.is_dir():
        mentions, layout, report = _last(run_dir, "mentions"), _last(run_dir, "layout"), _last(run_dir, "report")
    return {"course_id": course_id, "title": title or graph.get("title") or course_id, "meta": meta or {},
            "graph": graph, "mentions": mentions or [], "layout": layout, "report": report,
            "chapters": chapters_of(graph)}


@app.get("/runs")
def list_runs():
    """Every run folder with a finished graph, for the map and the player without a job."""
    out = []
    root = runs_dir()
    if root.is_dir():
        for d in sorted(root.iterdir()):
            g = _last(d, "graph") if d.is_dir() else None
            if g:
                out.append({"name": d.name, "title": g.get("title") or d.name, "videos": len(g["videos"]),
                            "concepts": len(g["concepts"]), "edges": len(g["edges"]),
                            "has_layout": bool(_last(d, "layout"))})
    return out


@app.get("/runs/{name}")
def run_course(name: str):
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "bad run name")
    d = runs_dir() / name
    g = _last(d, "graph") if d.is_dir() else None
    if not g:
        raise HTTPException(404, f"no finished run named {name}")
    return bundle(f"run:{name}", g.get("title") or name, {"videos": len(g["videos"])}, g, d)


@app.get("/courses/{course_id}/course")
def course_bundle(course_id: int):
    """A compiled course with everything the map and the player need."""
    with SessionLocal() as s:
        job = s.get(CompileJob, course_id)
        if not job:
            raise HTTPException(404, "no such course")
        if job.status != "ready" or not job.graph:
            raise HTTPException(409, f"course {course_id} is not compiled yet ({job.status})")
        return bundle(str(job.id), job.title or job.playlist, job.meta or {}, job.graph,
                      runs_dir() / f"job-{job.id}")


@app.get("/courses/{course_id}/graph")
def course_graph(course_id: int):
    """v1's route: a compiled course's graph with the mentions of the run."""
    with SessionLocal() as s:
        job = s.get(CompileJob, course_id)
        if not job:
            raise HTTPException(404, "no such course")
        if job.status != "ready" or not job.graph:
            raise HTTPException(409, f"course {course_id} is not compiled yet ({job.status})")
        mentions = _last(runs_dir() / f"job-{job.id}", "mentions") or []
        return {"course_id": job.id, "title": job.title or job.playlist, "meta": job.meta or {},
                "graph": job.graph, "mentions": mentions}


@app.post("/jobs/{job_id}/retry")
def retry_job(job_id: int):
    """Queue a failed (or waiting) job again; finished stages are cached, so it resumes cheaply."""
    with SessionLocal() as s:
        job = s.get(CompileJob, job_id)
        if not job:
            raise HTTPException(404, "no such job")
        if job.status not in ("failed", "waiting_for_gpu"):
            raise HTTPException(409, f"job {job_id} is {job.status}; only a failed or waiting job can be retried")
        job.status, job.retry_at, job.finished_at = "queued", None, None
        s.commit()
        return _job_summary(job)


@app.get("/jobs/{job_id}")
def job_status(job_id: int):
    with SessionLocal() as s:
        job = s.get(CompileJob, job_id)
        if not job:
            raise HTTPException(404, "no such job")
        config = job.config or pipeline_config()
        try:
            plan = compiler.pipeline_stages(config)
        except OSError:
            plan = [st["name"] for st in job.stages or []]
        summary = None
        if job.graph:
            g = job.graph
            summary = {"videos": len(g["videos"]), "segments": len(g["segments"]),
                       "concepts": len(g["concepts"]), "edges": len(g["edges"]),
                       "hidden": sum(1 for c in g["concepts"] if not c["taught"])}
        return {**_job_summary(job), "error": job.error, "meta": job.meta or {},
                "config": config, "pipeline": plan, "stages": job.stages or [],
                "attempts": job.attempts, "graph_summary": summary,
                "created_at": job.created_at.isoformat() + "Z",
                "finished_at": job.finished_at.isoformat() + "Z" if job.finished_at else None,
                "retry_at": job.retry_at.isoformat() + "Z" if job.retry_at else None}


class AnswerIn(BaseModel):
    graph: CourseGraph                  # in the real app this is loaded from the database
    states: dict[str, MasteryState]
    response: Response


@app.post("/responses")
def answer(body: AnswerIn):
    states = learner_model.update(body.states, body.graph, body.response)
    s = states[body.response.concept_id]
    target = None
    if s.misses_in_row >= 2:
        target = planner.remediation_target(body.graph, states, s.concept_id, s.remediation_attempts)
    return {"states": states, "remediation": target}


class PlacementIn(BaseModel):
    graph: CourseGraph                  # in the real app this is loaded from the database
    states: dict[str, MasteryState] | None = None     # None: the graph's BKT priors
    asked: list[str] = []
    limit: int = 12
    method: str = "information_gain"   # or "uncertainty", the baseline


@app.post("/placement/next")
def placement_next(body: PlacementIn):
    """The next placement question, by expected information gain. done=True when the
    question limit is reached or no question would remove enough uncertainty."""
    states = body.states or learner_model.initial_states(body.graph)
    try:
        choice = learner_model.choose_placement(states, body.graph, body.asked,
                                                limit=body.limit, method=body.method)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if choice is None:
        return {"done": True, "concept_id": None, "states": states}
    return {"done": False, **choice._asdict(), "states": states}


class PlanIn(BaseModel):
    graph: CourseGraph                  # in the real app this is loaded from the database
    states: dict[str, MasteryState] | None = None
    budget_minutes: float = 60.0
    goals: list[str] | None = None      # None: the whole course


@app.post("/plan")
def study_plan(body: PlanIn):
    """A study path within the time budget: enforced prerequisites first, mastered
    concepts skipped, in the instructor's order."""
    states = body.states or learner_model.initial_states(body.graph)
    unknown = [g for g in body.goals or [] if g not in states]
    if unknown:
        raise HTTPException(422, f"unknown goal concepts: {unknown}")
    return planner.plan(body.graph, states, body.budget_minutes, body.goals)
