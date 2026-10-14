"""E. Platform (owner: M3): API routes, database, compile worker. Glue only: the
learning logic lives in learner_model and planner, the pipeline in compiler.

backend/.env is loaded here, before db.py reads DATABASE_URL, so the API and the worker
see the same settings (keys, PIPELINE_CONFIG). Variables already set win."""
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
