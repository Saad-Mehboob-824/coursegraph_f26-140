"""Transcribe plug for development and fixture courses.

Each video's transcript comes from, in order: `chunks` inline in the playlist file (the
tiny_ds fixture), or transcripts/<video_id>.json next to the playlist file (or the
`transcripts_dir` param), a file in the lab API's shape: {"video_id", "source",
"segments": [{"start", "end", "text"}]}. The term-correction second pass of the real
plug can be switched on with fix_terms: true.
"""
from __future__ import annotations
import json
from pathlib import Path
from contracts import Transcript, TranscriptChunk
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.ingest.fixture import read_playlist
from modules.compiler.stages.transcribe.terms import apply_corrections, find_corrections


def load_transcript_file(path: Path, video_id: str) -> Transcript:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "chunks" in data:         # a Transcript dump
        return Transcript.model_validate({**data, "video_id": data.get("video_id", video_id)})
    segs = data["segments"] if isinstance(data, dict) else data
    source = data.get("source", "fixture") if isinstance(data, dict) else "fixture"
    chunks = [TranscriptChunk(start=round(float(s["start"]), 2), end=round(float(s["end"]), 2),
                              text=" ".join(str(s["text"]).split()))
              for s in segs if str(s["text"]).strip()]
    return Transcript(video_id=video_id, source=source, chunks=chunks,
                      language=data.get("language", "en") if isinstance(data, dict) else "en")


@register
class FixtureTranscripts:
    name = "transcribe.fixture"
    needs = ("videos",)
    produces = "transcripts"

    def run(self, ctx: PipelineContext, videos):
        data = read_playlist(ctx)
        inline = {v["id"]: v for v in data["videos"] if v.get("chunks")}
        folder = ctx.params.get("transcripts_dir")
        folder = Path(folder) if folder else (ctx.fixture_dir() or Path(".")) / "transcripts"
        out, sources = [], {}
        for v in videos:
            if v.id in inline:
                t = Transcript(video_id=v.id, source="captions",
                               chunks=[TranscriptChunk(**c) for c in inline[v.id]["chunks"]])
            else:
                path = folder / f"{v.id}.json"
                if not path.exists():
                    ctx.warn(f"{v.id}: no transcript in the playlist file or at {path}; skipped")
                    continue
                t = load_transcript_file(path, v.id)
            sources[v.id] = {"source": t.source, "chunks": len(t.chunks),
                             "seconds": round(t.chunks[-1].end, 1) if t.chunks else 0}
            out.append(t)
        ctx.save("sources", sources)
        if ctx.params.get("fix_terms", False):
            p = ctx.params
            fixes = find_corrections(out, min_count=int(p.get("term_min_count", 4)),
                                     min_len=int(p.get("term_min_len", 6)),
                                     max_rare=int(p.get("term_max_rare", 2)),
                                     ratio=float(p.get("term_ratio", 4.0)),
                                     protected=tuple(p.get("protected_terms", ())),
                                     skip_english=bool(p.get("term_skip_english", True)))
            out, log = apply_corrections(out, fixes)
            ctx.save("term_corrections", log)
            ctx.info(f"{len(log)} term corrections ({len(fixes)} distinct spellings)")
        ctx.info(f"{len(out)} transcripts from fixtures")
        return out
