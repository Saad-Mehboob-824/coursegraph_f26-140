"""Finding a quote in a transcript: exact word match first, then the closest run of words."""
from __future__ import annotations
import re
from difflib import SequenceMatcher


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """(normalised word, start, end) for every word of the text."""
    out = []
    for m in re.finditer(r"\S+", text):
        w = re.sub(r"^\W+|\W+$", "", m.group()).lower()
        if w:
            out.append((w, m.start(), m.end()))
    return out


def locate(quote: str, text: str, min_ratio: float = 0.8) -> tuple[int, int, float] | None:
    """Character span of the quote in the text and how well it matched (1.0 = exact):
    exact word match first, then the most similar run of words with at least min_ratio of
    them in common."""
    q = [w for w, *_ in word_spans(quote)]
    t = word_spans(text)
    if not q or len(q) > len(t):
        return None
    words = [w for w, *_ in t]
    n = len(q)
    for i in range(len(t) - n + 1):
        if words[i:i + n] == q:
            return t[i][1], t[i + n - 1][2], 1.0
    best, best_i = 0.0, None
    for i in range(len(t) - n + 1):
        r = SequenceMatcher(None, words[i:i + n], q, autojunk=False).ratio()
        if r > best:
            best, best_i = r, i
    if best_i is None or best < min_ratio:
        return None
    return t[best_i][1], t[best_i + n - 1][2], round(best, 3)


def names_concept(concept: str, quote: str) -> bool:
    """Some word of the concept (or its first four letters, for recursion/recursive)
    appears in the quote."""
    qwords = [w for w, *_ in word_spans(quote)]
    for c in (w for w, *_ in word_spans(concept)):
        if len(c) < 3:
            continue
        if any(q == c or (len(c) >= 4 and q.startswith(c[:4])) for q in qwords):
            return True
    return False


def sentence_around(text: str, pos: int) -> str:
    """The sentence of `text` that contains character position `pos`."""
    start = max(text.rfind(c, 0, pos) for c in ".!?") + 1
    ends = [i for i in (text.find(c, pos) for c in ".!?") if i >= 0]
    return text[start:min(ends) + 1 if ends else len(text)].strip()
