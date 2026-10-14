"""Compile worker: pulls queued jobs from the database, compiles them with the job's
pipeline config, saves the graph, and keeps the job's live progress (every stage, how far
it is, its last log lines) current for the web app. A job whose lab GPU API call fails
waits as waiting_for_gpu and is retried. Run with: python -m modules.platform.worker.run"""
import logging
import os
import time
import traceback
from datetime import datetime
from modules.compiler import GpuUnavailable, compile_playlist
from modules.platform.db import SessionLocal, claim_next_job, init_db, requeue_orphans, wait_for_gpu

CONFIG = os.getenv("PIPELINE_CONFIG", "configs/pipeline.dev.yaml")
RUNS = os.getenv("RUNS_DIR", "runs")
# the lab PC is only on while the team is in the lab; try again this often meanwhile
GPU_RETRY_SECONDS = float(os.getenv("GPU_RETRY_SECONDS", "600"))
SAVE_EVERY = 0.5          # seconds between progress writes while a stage is running


def work_once() -> bool:
    """Process one job if there is one. Returns True if a job was handled."""
    with SessionLocal() as s:
        job = claim_next_job(s)
        if not job:
            return False
        config = job.config or CONFIG
        print(f"=== job {job.id}: {job.title or job.playlist} (attempt {job.attempts}, {config})")
        t_start, last_save = time.perf_counter(), [0.0]
        try:
            job.stage, job.error, job.stages, job.progress = "starting", None, None, 0.0
            s.commit()

            def progress(event, job=job):
                stages = {st["name"]: st for st in (job.stages or [])}
                stages[event["name"]] = event
                job.stages = sorted(stages.values(), key=lambda st: st["index"])
                job.stage = event["name"]
                part = 1.0 if event["status"] == "done" else (
                    event["done"] / event["of"] if event.get("of") else 0.0)
                job.progress = round((event["index"] - 1 + part) / event["total"], 3)
                now = time.perf_counter()
                if event["status"] != "running" or now - last_save[0] >= SAVE_EVERY:
                    last_save[0] = now
                    s.commit()

            graph = compile_playlist(config, job.playlist, f"{RUNS}/job-{job.id}", on_stage=progress)
            job.graph = graph.model_dump(mode="json")
            job.status, job.progress, job.stage, job.error = "ready", 1.0, "done", None
            job.finished_at = datetime.utcnow()
            print(f"=== job {job.id}: ready, {len(graph.concepts)} concepts, {len(graph.edges)} edges "
                  f"in {time.perf_counter() - t_start:.0f} s")
        except GpuUnavailable as e:  # earlier stages are cached, so a retry resumes cheaply
            wait_for_gpu(job, str(e), GPU_RETRY_SECONDS)
            print(f"=== job {job.id}: waiting for the GPU ({e}); retry in {GPU_RETRY_SECONDS:.0f} s")
        except Exception as e:      # keep the worker alive; the job can be retried
            job.status, job.error = "failed", f"{e}\n{traceback.format_exc()[-2000:]}"
            job.finished_at = datetime.utcnow()
            print(f"=== job {job.id}: FAILED: {e}")
        s.commit()
        return True


def main(poll_seconds: float = 2.0) -> None:
    # gpu_api and llm log every call and its duration at INFO
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    init_db()
    with SessionLocal() as s:
        for job_id in requeue_orphans(s):
            print(f"=== job {job_id}: was running when the last worker stopped; queued again")
    print(f"worker started, default config {CONFIG}; waiting for jobs")
    while True:
        if not work_once():
            time.sleep(poll_seconds)


if __name__ == "__main__":
    main()
