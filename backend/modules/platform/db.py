"""Database setup. SQLite by default for development, PostgreSQL in deployment.
Only the compile-job table is defined here so far; add the tables from the ERD as
features need them (use Alembic migrations once the schema settles)."""
import os
from datetime import datetime, timedelta
from sqlalchemy import JSON, DateTime, Float, String, Text, create_engine, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./coursegraph.db")
engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class CompileJob(Base):
    __tablename__ = "compile_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    playlist: Mapped[str] = mapped_column(String(500))     # URL, YouTube id or fixture path
    playlist_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)     # channel, videos, length
    config: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # queued | running | waiting_for_gpu | ready | failed
    status: Mapped[str] = mapped_column(String(20), default="queued")
    stage: Mapped[str | None] = mapped_column(String(80), nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    graph: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    stages: Mapped[list | None] = mapped_column(JSON, nullable=True)   # one entry per stage
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    retry_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)  # waiting_for_gpu
    attempts: Mapped[int] = mapped_column(default=0)


def wait_for_gpu(job: CompileJob, reason: str, seconds: float) -> None:
    """Park a job until the lab GPU API is back; claim_next_job picks it up again later."""
    job.status, job.error = "waiting_for_gpu", reason
    job.retry_at = datetime.utcnow() + timedelta(seconds=seconds)


def requeue_orphans(session: Session) -> list[int]:
    """Jobs left "running" when a worker stopped (crash, Ctrl-C, restart) go back to the
    queue; cached stages make the rerun cheap. Call it when the only worker starts: with
    several workers, a running job may belong to another one."""
    orphans = session.scalars(select(CompileJob).where(CompileJob.status == "running")).all()
    for job in orphans:
        job.status, job.stage = "queued", "requeued after a worker restart"
    session.commit()
    return [j.id for j in orphans]


def init_db() -> None:
    Base.metadata.create_all(engine)


def claim_next_job(session: Session) -> CompileJob | None:
    """Take the oldest queued job, or a job waiting for the GPU whose retry time has come,
    and mark it running. On PostgreSQL use .with_for_update(skip_locked=True) so two
    workers never take the same job."""
    due = (CompileJob.status == "waiting_for_gpu") & (CompileJob.retry_at <= datetime.utcnow())
    q = (select(CompileJob).where(or_(CompileJob.status == "queued", due))
         .order_by(CompileJob.id).limit(1))
    if engine.dialect.name == "postgresql":
        q = q.with_for_update(skip_locked=True)
    job = session.scalars(q).first()
    if job:
        job.status = "running"
        job.attempts = (job.attempts or 0) + 1
        session.commit()
    return job
