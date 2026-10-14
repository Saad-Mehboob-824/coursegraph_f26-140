"""Split where the similarity between neighbouring sentence windows drops; tag recaps
and previews by cue phrases.

1. Every word gets a time (interpolated inside its transcript chunk) and words are
   grouped into sentences. Auto captions have no punctuation, so a transcript with
   almost no sentence ends is grouped into fixed windows of `unit_words` words instead.
2. Sentences are embedded with sentence-transformers. At each sentence boundary the
   mean of the `window` sentences before it is compared with the mean of the `window`
   after it; a boundary is a cut where that cosine similarity is a local minimum below
   `threshold`.
3. Segments shorter than `min_seconds` are merged across their weakest cut; segments
   longer than `max_seconds` are split at their lowest-similarity boundary.
4. A segment whose opening `cue_sentences` sentences contain a recap cue ("last time")
   is a recap, a preview cue ("next week") a preview.

Params: model (default all-MiniLM-L6-v2), device, threshold (0.4), window (2),
min_seconds (60), max_seconds (360), unit_words (25), cue_sentences (2),
recap_cues, preview_cues.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
import numpy as np
from contracts import Segment, SegmentKind, Transcript
from modules.compiler.models import ModelSpec, model_path, pick_device
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.segment.per_chunk import PREVIEW_CUES, RECAP_CUES

DEFAULT_MODEL = "all-MiniLM-L6-v2"
MORE_RECAP_CUES = ("last lecture", "last week", "to recap", "in summary", "to summarize",
                   "as we saw", "we saw last")
MORE_PREVIEW_CUES = ("next lecture", "in the next video", "next video", "coming up",
                     "we will look at next", "we'll see later", "we'll look at next")
MAX_SENTENCE_WORDS = 60         # a run-on caption line still gets cut


@dataclass
class Sentence:
    text: str
    start: float
    end: float


def timed_words(t: Transcript) -> list[tuple[str, float, float]]:
    """(word, start, end), spreading each chunk's time evenly over its characters."""
    out = []
    for c in t.chunks:
        words = c.text.split()
        total = sum(len(w) + 1 for w in words) or 1
        pos, span = 0, max(c.end - c.start, 0.0)
        for w in words:
            a = c.start + span * pos / total
            pos += len(w) + 1
            out.append((w, a, c.start + span * pos / total))
    return out


def sentences_of(t: Transcript, unit_words: int = 25) -> list[Sentence]:
    words = timed_words(t)
    if not words:
        return []
    ends = sum(1 for w, *_ in words if re.search(r"[.!?][\"')\]]*$", w))
    punctuated = ends * 60 >= len(words)          # at least one sentence end per 60 words
    out, cur = [], []
    for i, wt in enumerate(words):
        cur.append(wt)
        w = wt[0]
        nxt = words[i + 1][0] if i + 1 < len(words) else ""
        if punctuated:
            done = (re.search(r"[.!?][\"')\]]*$", w) and (not nxt or nxt[0].isupper()
                                                         or nxt[0].isdigit())) \
                or len(cur) >= MAX_SENTENCE_WORDS
        else:
            done = len(cur) >= unit_words
        if done or i + 1 == len(words):
            out.append(Sentence(" ".join(x[0] for x in cur), cur[0][1], cur[-1][2]))
            cur = []
    return out


_MODELS: dict[tuple, object] = {}


def embed(texts: list[str], model: str, device: str) -> np.ndarray:
    """Unit-length sentence embeddings, one row per text."""
    from sentence_transformers import SentenceTransformer
    key = (model, device)
    if key not in _MODELS:
        _MODELS[key] = SentenceTransformer(model_path(ModelSpec("sentence", model)), device=device)
    return np.asarray(_MODELS[key].encode(texts, batch_size=32, normalize_embeddings=True,
                                          show_progress_bar=False))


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

    # too short: drop the weaker of the cuts around it (the one with higher similarity)
    while True:
        short = [k for k, (a, b) in enumerate(spans(cuts)) if length(a, b) < min_s]
        if not short or not cuts:
            break
        k = short[0]
        around = [c for c in (cuts[k - 1] if k > 0 else None,
                              cuts[k] if k < len(cuts) else None) if c is not None]
        cuts.remove(max(around, key=lambda c: sim[c]))

    # too long: cut at the lowest similarity that leaves both halves long enough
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


def kind_of(opening: str, recap_cues, preview_cues) -> SegmentKind:
    low = opening.lower()
    if any(k in low for k in recap_cues):
        return SegmentKind.recap
    if any(k in low for k in preview_cues):
        return SegmentKind.preview
    return SegmentKind.lecture


@register
class EmbeddingDropSegmenter:
    name = "segment.embedding_drop"
    needs = ('transcripts',)
    produces = "segments"

    @classmethod
    def models(cls, params):
        return [ModelSpec("sentence", params.get("model", DEFAULT_MODEL))]

    def run(self, ctx: PipelineContext, transcripts):
        p = ctx.params
        model = p.get("model", DEFAULT_MODEL)
        device = pick_device(p.get("device", "auto"))
        threshold, window = float(p.get("threshold", 0.4)), int(p.get("window", 2))
        min_s, max_s = float(p.get("min_seconds", 60)), float(p.get("max_seconds", 360))
        n_cue = int(p.get("cue_sentences", 2))
        recap_cues = tuple(p.get("recap_cues", RECAP_CUES + MORE_RECAP_CUES))
        preview_cues = tuple(p.get("preview_cues", PREVIEW_CUES + MORE_PREVIEW_CUES))
        out: list[Segment] = []
        for k, t in enumerate(transcripts, start=1):
            ctx.progress(k - 1, len(transcripts), f"video {k} of {len(transcripts)}")
            sents = sentences_of(t, int(p.get("unit_words", 25)))
            if not sents:
                ctx.info(f"WARNING {t.video_id}: empty transcript, no segments")
                continue
            sim = gap_similarity(embed([s.text for s in sents], model, device), window)
            cuts = choose_cuts(sents, sim, threshold, min_s, max_s)
            edges = [0] + cuts + [len(sents)]
            for k in range(len(edges) - 1):
                part = sents[edges[k]:edges[k + 1]]
                end = sents[edges[k + 1]].start if edges[k + 1] < len(sents) else part[-1].end
                out.append(Segment(
                    id=f"{t.video_id}-s{k + 1}", video_id=t.video_id,
                    start=round(part[0].start, 2), end=round(end, 2),
                    text=" ".join(s.text for s in part),
                    kind=kind_of(" ".join(s.text for s in part[:n_cue]), recap_cues, preview_cues)))
            lens = [s.end - s.start for s in out if s.video_id == t.video_id]
            ctx.info(f"{t.video_id}: {len(sents)} sentences -> {len(lens)} segments "
                     f"({min(lens):.0f}-{max(lens):.0f} s)")
        kinds = {k.value: sum(1 for s in out if s.kind == k) for k in SegmentKind}
        ctx.info(f"{len(out)} segments {kinds}")
        return out
