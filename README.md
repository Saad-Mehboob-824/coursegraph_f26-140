# CourseGraph v1.1

CourseGraph turns a YouTube playlist of lectures into a course graph: the concepts the
course covers, the timestamped segment that teaches each one, and the prerequisite links
between them, each backed by a quote from the transcript.

v1.1 is a rewrite of the v1 compile pipeline (`../coursegraph_v-1`), whose graphs were too
noisy to read. `DIAGNOSIS.md` says what went wrong and what changed. The inputs, the run
folder layout, the lab GPU API and the web stack are the same as v1, so the two can be
compared directly.

## What is different from v1

| | v1 | v1.1 |
|---|---|---|
| LLM and Whisper calls | called directly | behind adapters with offline modes (`oracle`, `replay`, `fixture`) |
| LLM output | loose JSON, one retry | strict schema, quote located in the transcript, retries that name the error |
| LLM input | segment parts, no overlap | timestamped lines in chunks with overlapping lines |
| Merge | exact name | canonical names, stems, aliases, minimum support |
| Roles | second LLM pass plus bare cue words | from the extraction call, corrected by precise phrase rules |
| Edges | every co-occurrence, flat 0.6 | evidence in course order, graded score, pruning with reasons |
| Layout | prerequisite depth, computed in the browser | one group per video in course order, computed by the pipeline |
| Traceability | log lines | a side artifact per decision, a manifest, a report |
| After compiling | map only | map and a preview player synced with it |

Measured on the two courses v1 really compiled (see `scripts/compare_with_v1.py`). The
"offline" columns replay v1's own Qwen3-8B mentions through the new stages. The "real LLM"
column is a full v1.1 extraction by Qwen3-8B on the lab GPU on 2026-11-17
(`configs/pipeline.hybrid.yaml`, 122 chunks, 3 needed one retry, none skipped).

| | linked lists v1 | v1.1 offline | v1.1 real LLM | copulas v1 | v1.1 offline |
|---|---|---|---|---|---|
| concepts | 69 | 37 | 41 | 238 | 51 |
| mentioned once | 41% | 0% | 0% | 76% | 0% |
| never taught | 35% | 14% | 12% | 58% | 18% |
| no link at all | 33% | 8% | 10% | 39% | 24% |
| highest degree | 21 | 9 | 13 | 13 | 11 |
| cycles to cut | yes | 0 | 0 | yes | 0 |

Known limits seen in the real run: the model still names code-level things in a
programming course ("print function", "create function"), and it sometimes spells one
function two ways ("add node function", "addnode function"). `07_merge.dropped.json` and
`07_merge.kept_apart.json` show what the merge did about each name.

## The pipeline

A config lists one plug per step. Each step saves its artifact to
`backend/runs/<name>/NN_<artifact>.json` and its decision logs next to it as
`NN_<step>.<log>.json`. `manifest.json` lists every file, timing and warning.

| # | Step | Plug | What it does | Decision logs |
|---|---|---|---|---|
| 1 | ingest | `ingest.youtube`, `ingest.fixture` | videos in playlist order | |
| 2 | transcribe | `transcribe.captions_then_whisper`, `transcribe.fixture` | captions first, then Whisper; term spelling fixes | `sources`, `term_corrections` |
| 3 | segment | `segment.sentence_windows`, `segment.embedding_drop` | teaching segments of about 150 s | `cuts` |
| 4 | chunk | `chunk.lines` | numbered, timestamped lines; 250 words per chunk; 2 lines of overlap | `stats` |
| 5 | extract | `extract.llm` | one strict JSON reply per chunk: name, canonical, kind, role, importance, quote, line, definition | `attempts`, `rejected` |
| 6 | roles | `label_roles.rules` | phrase rules for review and forward; recap and preview segments | `changes` |
| 7 | merge | `merge.canonical` | one concept per idea; drops noise; picks the teaching segment | `joins`, `groups`, `dropped`, `confirmed` |
| 8 | edges | `edges.evidence` | prerequisite links with direction, score and pruning | `candidates`, `skipped`, `pruned` |
| 9 | calibrate | `calibrate.basic` | cycle cuts, enforced or soft, segment titles | `cycles` |
| 10 | layout | `layout.layered` | node positions, one group per video, views | |
| 11 | report | `report.summary` | the numbers in the table above for this run | |

When a graph looks wrong, open `NN_report.json` first, then the log of the stage it points
at. `07_merge.dropped.json` says why a concept is missing. `08_edges.pruned.json` and
`08_edges.skipped.json` say why a link is missing.

## Setup

Python 3.10 or later and Node 22 or later.

```bash
cd backend
pip install -r requirements.txt
```

```bash
cd frontend
npm install
```

Copy `backend/.env.example` to `backend/.env` and fill in `YOUTUBE_API_KEY` and
`GPU_API_KEY`. Keep real keys only in `.env`, which git ignores; `.env.example` is meant
to be committed with empty values.

## Running without the models

Everything below works with the lab PC off and no network.

```bash
cd backend
pytest
```

```bash
python -m modules.compiler.cli run --config configs/pipeline.fixture.yaml --playlist fixtures/courses/neso_linked_list/playlist.json --out runs/neso
```

```bash
python scripts/compare_with_v1.py --run runs/neso --course neso_linked_list
```

The fixture course is the Neso Academy playlist as v1 transcribed it with Whisper on the
lab. The LLM is replaced by the `oracle` adapter, which answers extraction prompts from
the mentions Qwen3-8B really returned in the v1 run. `fixtures/courses/copula_short_course`
is a second course; point `extract.llm.fixture` at its `mentions.json`.

## Running with the real models

The adapters call the same lab API as v1: `GPU_API_URL`, `GPU_API_KEY` sent as
`X-API-Key`, `/api/status`, `/api/load`, `/api/chat`, `/api/transcribe`.

Check the lab:

```bash
python scripts/download_models.py --config configs/pipeline.remote.yaml --verify
```

Compile a playlist end to end (captions or Whisper, MiniLM segmentation, Qwen3-8B):

```bash
python -m modules.compiler.cli run --config configs/pipeline.remote.yaml --playlist "https://www.youtube.com/playlist?list=..." --out runs/my_course
```

Try the real LLM on recorded transcripts, without downloading audio:

```bash
python -m modules.compiler.cli run --config configs/pipeline.hybrid.yaml --playlist fixtures/courses/neso_linked_list/playlist.json --out runs/neso_llm
```

LLM replies are cached in `backend/cache/llm`, so an interrupted run resumes where it
stopped. With `record: true` every reply is also saved in `backend/fixtures/recorded`, and
`configs/pipeline.replay.yaml` replays that run later with the lab off.

Rerun one stage from saved artifacts:

```bash
python -m modules.compiler.cli run-stage edges --run runs/my_course
```

## The web app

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

Open http://localhost:5173. Every finished run folder in `backend/runs` appears in the
sidebar under "Compiled runs", so a fixture run can be viewed without the worker.

- **Course map** (`/course/<id>/map`): one foldable group per video in course order,
  a view per video, search, and a drawer with the evidence for each concept and link.
- **Preview player** (`/course/<id>/player`): the whole course plays through, video
  after video, with the page's own controls. The current segment and concept are
  highlighted on the scrub bar, in the chapter list and on the map. A click on a map node
  or a chapter line seeks the player there. YouTube videos use the IFrame Player API; a
  video with `source: file` and a `url` in the playlist file plays in a `<video>` element.

`<id>` is a compile job id, or `run:<folder>` for a run folder, for example
`/course/run:neso/player`.

## Layout of the repository

```
backend/
  contracts/            shared shapes (course graph 0.2, layout); 0.1 graphs still load
  modules/compiler/
    adapters/           llm.py, oracle.py, whisper.py, embeddings.py
    prompts/            extract.txt, roles.txt, same_concept.txt
    stages/             one folder per step
    normalise.py        canonical concept names
    textmatch.py        locating quotes in transcripts
  modules/platform/     FastAPI routes, database, compile worker
  configs/              dev, fixture, hybrid, remote, replay
  fixtures/courses/     two real courses recorded from v1
  scripts/              make_fixtures_from_v1.py, compare_with_v1.py, download_models.py
  tests/                107 tests, no network, no model
frontend/src/
  graph/layered.ts      the map renderer that reads the layout artifact
  player/adapter.ts     YouTube and local-file players behind one interface
  pages/Player.tsx      the preview player
```
