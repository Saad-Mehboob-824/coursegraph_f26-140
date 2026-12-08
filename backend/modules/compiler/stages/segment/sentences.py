"""Timed sentences of a transcript, shared by the segmenters and the chunker.

Every word gets a time, spread evenly over the characters of its transcript chunk, and
words are grouped into sentences at sentence-final punctuation. Auto captions have no
punctuation: a transcript with almost no sentence ends is grouped into fixed windows of
`unit_words` words instead. Each sentence remembers the pause before it (the gap between
the end of the previous transcript chunk and the start of its own), a cheap and reliable
topic-boundary signal.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from contracts import SegmentKind, Transcript

MAX_SENTENCE_WORDS = 60         # a run-on caption line still gets cut
END = re.compile(r"[.!?][\"')\]]*$")

RECAP_CUES = ("last time", "previously", "recap", "last lecture", "last week", "to recap",
              "in summary", "to summarize", "to summarise", "as we saw", "we saw last",
              "in the previous video", "in the previous lecture")
PREVIEW_CUES = ("next week", "next time", "later we will", "we will see later", "next lecture",
                "in the next video", "next video", "coming up", "we will look at next",
                "we'll see later", "we'll look at next")


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    gap_before: float = 0.0     # silence between the previous transcript chunk and this one
    words: int = 0


def timed_words(t: Transcript) -> list[tuple[str, float, float, float]]:
    """(word, start, end, gap_before_chunk) with each chunk's time spread over its characters."""
    out = []
    prev_end = None
    for c in t.chunks:
        words = c.text.split()
        total = sum(len(w) + 1 for w in words) or 1
        pos, span = 0, max(c.end - c.start, 0.0)
        gap = max(c.start - prev_end, 0.0) if prev_end is not None else 0.0
        for i, w in enumerate(words):
            a = c.start + span * pos / total
            pos += len(w) + 1
            out.append((w, a, c.start + span * pos / total, gap if i == 0 else 0.0))
        prev_end = c.end
    return out


def is_punctuated(words: list[tuple]) -> bool:
    ends = sum(1 for w, *_ in words if END.search(w))
    return ends * 60 >= len(words)          # at least one sentence end per 60 words


def sentences_of(t: Transcript, unit_words: int = 25) -> list[Sentence]:
    words = timed_words(t)
    if not words:
        return []
    punctuated = is_punctuated(words)
    out, cur, gap = [], [], 0.0
    for i, wt in enumerate(words):
        if not cur:
            gap = wt[3]
        elif wt[3] > gap:
            gap = max(gap, wt[3]) if len(cur) < 3 else gap
        cur.append(wt)
        w = wt[0]
        nxt = words[i + 1][0] if i + 1 < len(words) else ""
        if punctuated:
            done = (END.search(w) and (not nxt or nxt[0].isupper() or nxt[0].isdigit())) \
                or len(cur) >= MAX_SENTENCE_WORDS
        else:
            # unpunctuated captions: a long pause also ends a unit
            done = len(cur) >= unit_words or (len(cur) >= unit_words // 2 and i + 1 < len(words)
                                              and words[i + 1][3] >= 1.5)
        if done or i + 1 == len(words):
            out.append(Sentence(" ".join(x[0] for x in cur), cur[0][1], cur[-1][2], gap, len(cur)))
            cur = []
    return out


def kind_of(opening: str, recap_cues=RECAP_CUES, preview_cues=PREVIEW_CUES) -> SegmentKind:
    low = opening.lower()
    if any(k in low for k in recap_cues):
        return SegmentKind.recap
    if any(k in low for k in preview_cues):
        return SegmentKind.preview
    return SegmentKind.lecture
