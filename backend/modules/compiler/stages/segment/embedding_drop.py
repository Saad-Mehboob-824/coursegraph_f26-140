"""Split where the similarity between neighbouring sentence windows drops (v1's segmenter,
with the embedding model behind adapters/embeddings.py so it can run without MiniLM).

1. Timed sentences (sentences.py).
2. Sentences are embedded; at each boundary the mean of the `window` sentences before it
   is compared with the mean of the `window` after; a boundary is a cut where that cosine
   similarity is a local minimum below `threshold`.
3. Segments shorter than `min_seconds` are merged across their weakest cut; segments
   longer than `max_seconds` are split at their lowest-similarity boundary.
4. Recap and preview segments are tagged by their opening cues.

Params: embedder (sentence_transformers | hashing), model (default all-MiniLM-L6-v2),
device, threshold (0.4), window (2), min_seconds (60), max_seconds (360), unit_words (25),
cue_sentences (2), recap_cues, preview_cues.
"""
from __future__ import annotations
import numpy as np
from contracts import Segment, Transcript
from modules.compiler.adapters.embeddings import (HashingEmbedder, SentenceTransformerEmbedder,
                                                  embedder_models)
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.segment.sentences import (PREVIEW_CUES, RECAP_CUES, Sentence,
                                                       kind_of, sentences_of)


def embed(texts: list[str], model: str, device: str) -> np.ndarray:
    """Unit-length MiniLM sentence embeddings, one row per text."""
    return SentenceTransformerEmbedder(model=model, device=device).embed(texts)


def gap_similarity(vectors: np.ndarray, window: int) -> np.ndarray:
    """sim[i] compares the `window` sentences before boundary i with the ones after it.
    Boundary i sits before sentence i, for i = 1 .. n-1 (sim[0] is unused)."""
    n = len(vectors)
    sim = np.ones(n)
    for i in range(1, n):
        a = vectors[max(0, i - window):i].mean(axis=0)
        b = vectors[i:i + window].mean(axis=0)
        sim[i] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return sim


def choose_cuts(sents: list[Sentence], sim: np.ndarray, threshold: float,
                min_s: float, max_s: float) -> list[int]:
    """Boundaries (sentence indexes) that start a new segment."""
    n = len(sents)
    cuts = [i for i in range(1, n) if sim[i] < threshold
            and sim[i] <= sim[i - 1] and (i + 1 >= n or sim[i] <= sim[i + 1])]

    def spans(cs):
        edges = [0] + cs + [n]
        return [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]

    def length(a, b):
        return sents[b - 1].end - sents[a].start

    while True:
        short = [k for k, (a, b) in enumerate(spans(cuts)) if length(a, b) < min_s]
        if not short or not cuts:
            break
        k = short[0]
        around = [c for c in (cuts[k - 1] if k > 0 else None,
                              cuts[k] if k < len(cuts) else None) if c is not None]
        cuts.remove(max(around, key=lambda c: sim[c]))

    changed = True
    while changed:
        changed = False
        for a, b in spans(cuts):
            if length(a, b) <= max_s or b - a < 2:
                continue
            inside = list(range(a + 1, b))
            fair = [i for i in inside if length(a, i) >= min_s and length(i, b) >= min_s]
            pick = min(fair or inside, key=lambda i: sim[i] if fair else abs(length(a, i) - length(i, b)))
            cuts = sorted(cuts + [pick])
            changed = True
            break
    return cuts


@register
class EmbeddingDropSegmenter:
    name = "segment.embedding_drop"
    needs = ("transcripts",)
    produces = "segments"

    @classmethod
    def models(cls, params):
        return embedder_models(params)

    def run(self, ctx: PipelineContext, transcripts):
        p = ctx.params
        kind = str(p.get("embedder", "sentence_transformers"))
        if kind not in ("sentence_transformers", "hashing"):
            raise ValueError(f"unknown embedder {kind!r}; choose sentence_transformers or hashing")
        model, device = p.get("model", "all-MiniLM-L6-v2"), p.get("device", "auto")
        hashing = HashingEmbedder(dim=p.get("dim", 512)) if kind == "hashing" else None
        threshold, window = float(p.get("threshold", 0.4)), int(p.get("window", 2))
        min_s, max_s = float(p.get("min_seconds", 60)), float(p.get("max_seconds", 360))
        n_cue = int(p.get("cue_sentences", 2))
        recap = tuple(p.get("recap_cues", RECAP_CUES))
        preview = tuple(p.get("preview_cues", PREVIEW_CUES))
        ctx.info(f"embeddings: {hashing.describe() if hashing else model}")
        out: list[Segment] = []
        reasons: dict[str, str] = {}
        for k, t in enumerate(transcripts, start=1):
            ctx.progress(k - 1, len(transcripts), f"video {k} of {len(transcripts)}")
            sents = sentences_of(t, int(p.get("unit_words", 25)))
            if not sents:
                ctx.warn(f"{t.video_id}: empty transcript, no segments")
                continue
            texts = [s.text for s in sents]
            vectors = hashing.embed(texts) if hashing else embed(texts, model, device)
            sim = gap_similarity(vectors, window)
            cuts = choose_cuts(sents, sim, threshold, min_s, max_s)
            edges = [0] + cuts + [len(sents)]
            for idx in range(len(edges) - 1):
                part = sents[edges[idx]:edges[idx + 1]]
                end = sents[edges[idx + 1]].start if edges[idx + 1] < len(sents) else part[-1].end
                why = "start" if idx == 0 else f"similarity {sim[edges[idx]]:.2f}"
                seg = Segment(id=f"{t.video_id}-s{idx + 1}", video_id=t.video_id, index=idx + 1,
                              start=round(part[0].start, 2), end=round(end, 2),
                              text=" ".join(s.text for s in part),
                              kind=kind_of(" ".join(s.text for s in part[:n_cue]), recap, preview),
                              cut_reason=why)
                out.append(seg)
                reasons[seg.id] = why
            lens = [s.end - s.start for s in out if s.video_id == t.video_id]
            ctx.info(f"{t.video_id}: {len(sents)} sentences -> {len(lens)} segments "
                     f"({min(lens):.0f}-{max(lens):.0f} s)")
        ctx.save("cuts", reasons)
        ctx.info(f"{len(out)} segments")
        return out
