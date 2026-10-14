# CourseGraph

CourseGraph turns a YouTube playlist of computing lectures into a **course graph**: the
concepts the course covers, the timestamped segment that teaches each one, and the
prerequisite links between them, each backed by a quote from the transcript. An adaptive
course then runs on that graph: a placement test, a study path fitted to the learner's
time, and remediation that opens the exact segment a missing prerequisite is taught in.

Final Year Project (FYP F26-140).

## How it runs

```
LAPTOP / SERVER (no GPU)                          LAB PC (RTX 3080), Cloudflare tunnel
------------------------------------------        ------------------------------------
web app (React, Vite)        :5173                Local LLM + Whisper API
API (FastAPI, uvicorn)       :8000                  Qwen3-8B (4-bit), faster-whisper medium
compile worker               runs the pipeline -->  /api/chat, /api/transcribe, ...
database                     SQLite (dev), PostgreSQL (deployment)
```

The LLM is never run locally: concept extraction and role labelling always call the lab
GPU API. Everything else runs on the laptop or server. When the lab PC is off, compile
jobs wait as "waiting for the GPU" and are retried automatically.

## The compile pipeline

A config file lists one plug per step; each step saves its output to
`backend/runs/<job>/NN_<artifact>.json`, so any step can be rerun on its own.

| # | Step | Plug (`configs/pipeline.remote.yaml`) | What it does |
|---|---|---|---|
| 1 | ingest | `ingest.youtube` | YouTube Data API v3: videos in playlist order, titles, lengths |
| 2 | transcribe | `transcribe.captions_then_whisper` | English captions first; otherwise Whisper on the lab (only when audio download is allowed); then fixes misspelled course terms |
| 3 | segment | `segment.embedding_drop` | MiniLM sentence embeddings, cut where the topic changes |
| 4 | extract | `extract.llm` | Qwen3-8B returns every concept mention with its exact quote and time |
| 5 | label roles | `label_roles.llm` | cue words, then Qwen3-8B: teach, use, review or forward |
| 6 | merge | `merge.exact_name` | one concept per name, and where it is taught |
| 7 | edges | `edges.evidence` | A before B when the segment teaching B uses A |
| 8 | calibrate | `calibrate.basic` | break cycles, mark trusted links for the planner |

`configs/pipeline.dev.yaml` runs the same steps with fixture plugs and no models or
network, on the hand-made course in `backend/fixtures/playlists/tiny_ds.json`.

## Repository layout

```
backend/
  contracts/        shared Pydantic shapes; modules talk only through these
  modules/
    compiler/       the pipeline, its plugs, the lab API client, the LLM client
    learner_model/  BKT mastery estimates, placement by expected information gain
    planner/        study path within a time budget, remediation
    assessment/     question flaw filter
    platform/       FastAPI routes, database, compile worker
  configs/          pipeline configs (dev, remote)
  scripts/          download_models.py (local models), precompile.py (batch compiles)
  eval/             gold-set labelling and scoring tools
  fixtures/         fixture course and recorded API replies for the tests
  tests/            pytest suite (no network needed)
frontend/
  src/              React + TypeScript: pages, components, the prototype's stylesheets
```

## Setup

You need Python 3.10 or later (3.11+ recommended), Node 22 LTS or later, a YouTube Data
API v3 key, and the key for the lab GPU API.

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
```

Fill in `backend/.env`: `YOUTUBE_API_KEY`, `GPU_API_KEY`, and set
`PIPELINE_CONFIG=configs/pipeline.remote.yaml` for real playlists. Then fetch the small
local models (MiniLM, and Whisper small as the fallback) and check the lab API, which
also loads Qwen3-8B on the lab GPU:

```bash
python scripts/download_models.py --verify
```

```bash
cd frontend
npm install
```

## Running

Three terminals. In `backend/`:

```bash
python -m uvicorn modules.platform.api.main:app --port 8000 --reload
```

```bash
python -u -m modules.platform.worker.run
```

In `frontend/`:

```bash
npm run dev
```

Open http://localhost:5173, paste a playlist link, and follow the compile live. The
worker terminal prints every step and every lab API call with its duration.

A playlist can also be compiled from the command line (in `backend/`):

```bash
python -m modules.compiler.cli run --config configs/pipeline.remote.yaml --playlist "https://www.youtube.com/playlist?list=..." --out runs/my_course
```

```bash
python -m modules.compiler.cli run-stage segment --run runs/my_course
```

## Tests

```bash
cd backend
pytest
```

The tests never touch the network: YouTube, captions, Whisper, embeddings and the lab API
are replaced by recorded replies in `backend/fixtures/`.

## Notes

- **Captions** are read with `youtube-transcript-api`, which fetches the caption tracks
  the YouTube player shows (manual, or YouTube's auto-generated English). YouTube can
  block this from an IP for a while; the job then says so, and Retry tries again.
- **Audio download** is off by default (`allow_audio_download: false`). Turn it on only
  for openly licensed playlists such as MIT OpenCourseWare; the audio then goes to
  Whisper on the lab GPU.
- **Caching:** playlists, captions, transcripts and LLM replies are cached in
  `backend/cache/`, so nothing is fetched or asked twice and an interrupted compile
  resumes cheaply.
- **Secrets** stay in `backend/.env`, which git ignores.

## Status

Built: the full compile pipeline above, the gold-set tools, the API with live compile
progress, and the web app's Add a course and Compile screens. Next: the course screens
(overview, placement test, study path, player with checkpoints, remediation, mastery map).
