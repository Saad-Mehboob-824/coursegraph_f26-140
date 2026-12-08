"""Deterministic topic segmentation without a model.

Sentences are partitioned into segments of about `target_seconds` (never shorter than
`min_seconds`, never longer than `max_seconds` unless one sentence is) by dynamic
programming: the cost of a segment grows with its distance from the target length, and a
boundary earns a bonus when a long pause precedes it (`pause_s`) or the sentence opens
with a topic cue ("now", "next", "so let's", "moving on", ...). The same transcript always
gives the same cuts, and every segment records why it starts where it does.

Params: target_seconds (150), min_seconds (60), max_seconds (300), pause_s (2.0),
unit_words (25), cue_sentences (2), topic_cues, recap_cues, preview_cues.
"""
from __future__ import annotations
import re
from contracts import Segment, Transcript
from modules.compiler.stage import PipelineContext, register
from modules.compiler.stages.segment.sentences import (PREVIEW_CUES, RECAP_CUES, Sentence,
                                                       kind_of, sentences_of)

TOPIC_CUES = ("now,", "now let", "now we", "now the", "next,", "next we", "next thing", "so let's",
              "so let us", "let's now", "let us now", "moving on", "the next", "another",
              "okay so", "okay now", "all right", "alright", "in this video", "in this lecture",
              "in this presentation", "today", "so far", "let's look at", "let's see",
              "let us look", "let us see", "we will now", "we now", "first of all", "secondly",
              "finally", "the second", "the third")


def boundary_bonus(s: Sentence, pause_s: float, cues: tuple[str, ...]) -> tuple[float, str]:
    bonus, why = 0.0, ""
    if s.gap_before >= pause_s:
        bonus += min(1.0, s.gap_before / (2 * pause_s)) + 0.6
        why = f"pause {s.gap_before:.1f} s"
    low = s.text.lower()
    for cue in cues:
        if low.startswith(cue) or re.match(rf"^(and|so|ok|okay|right)[,]? {re.escape(cue)}", low):
            bonus += 0.8
            why = (why + ", " if why else "") + f"cue '{cue.strip(',')}'"
            break
    return bonus, why


def partition(sents: list[Sentence], target: float, min_s: float, max_s: float,
              pause_s: float, cues: tuple[str, ...]) -> list[tuple[int, str]]:
    """Start indexes of the segments and why each cut was made."""
    n = len(sents)
    if n == 0:
        return []
    bonus = [(0.0, "start")] + [boundary_bonus(sents[i], pause_s, cues) for i in range(1, n)]
    INF = float("inf")
    dp = [INF] * (n + 1)
    back = [-1] * (n + 1)
    dp[0] = 0.0

    def length(a, b):
        return sents[b - 1].end - sents[a].start

    for j in range(1, n + 1):
        i = j - 1
        while i >= 0:
            L = length(i, j)
            if L > max_s and i < j - 1:
                break
            if L < min_s and j < n and i > 0:
                i -= 1
                continue
            cost = ((L - target) / target) ** 2
            if j == n and L < min_s:                  # a short tail is allowed, but not free
                cost += 0.5
            cost -= bonus[i][0] if i > 0 else 0.0
            total = dp[i] + cost + 0.05               # a small price per segment
            if total < dp[j]:
                dp[j], back[j] = total, i
            i -= 1
        if dp[j] == INF:                              # one sentence longer than max_s
            dp[j], back[j] = dp[j - 1] + 1.0, j - 1
    starts, j = [], n
    while j > 0:
        i = back[j]
        starts.append(i)
        j = i
    starts.reverse()
    out = []
    for i in starts:
        why = bonus[i][1] if i > 0 and bonus[i][0] > 0 else ("start" if i == 0 else "length")
        out.append((i, why))
    return out


@register
class SentenceWindowSegmenter:
    name = "segment.sentence_windows"
    needs = ("transcripts",)
    produces = "segments"

    def run(self, ctx: PipelineContext, transcripts):
        p = ctx.params
        target = float(p.get("target_seconds", 150))
        min_s, max_s = float(p.get("min_seconds", 60)), float(p.get("max_seconds", 300))
        pause_s = float(p.get("pause_s", 2.0))
        n_cue = int(p.get("cue_sentences", 2))
        cues = tuple(p.get("topic_cues", TOPIC_CUES))
        recap = tuple(p.get("recap_cues", RECAP_CUES))
        preview = tuple(p.get("preview_cues", PREVIEW_CUES))
        out: list[Segment] = []
        reasons: dict[str, str] = {}
        for k, t in enumerate(transcripts, start=1):
            ctx.progress(k - 1, len(transcripts), f"video {k} of {len(transcripts)}")
            sents = sentences_of(t, int(p.get("unit_words", 25)))
            if not sents:
                ctx.warn(f"{t.video_id}: empty transcript, no segments")
                continue
            cuts = partition(sents, target, min_s, max_s, pause_s, cues)
            edges = [c for c, _ in cuts] + [len(sents)]
            for idx in range(len(cuts)):
                a, b = edges[idx], edges[idx + 1]
                part = sents[a:b]
                end = sents[b].start if b < len(sents) else part[-1].end
                seg = Segment(id=f"{t.video_id}-s{idx + 1}", video_id=t.video_id, index=idx + 1,
                              start=round(part[0].start, 2), end=round(end, 2),
                              text=" ".join(s.text for s in part),
                              kind=kind_of(" ".join(s.text for s in part[:n_cue]), recap, preview),
                              cut_reason=cuts[idx][1])
                out.append(seg)
                reasons[seg.id] = seg.cut_reason
            lens = [s.end - s.start for s in out if s.video_id == t.video_id]
            ctx.info(f"{t.video_id}: {len(sents)} sentences -> {len(lens)} segments "
                     f"({min(lens):.0f}-{max(lens):.0f} s)")
        ctx.save("cuts", reasons)
        kinds = {}
        for s in out:
            kinds[s.kind.value] = kinds.get(s.kind.value, 0) + 1
        ctx.info(f"{len(out)} segments {kinds}")
        return out
