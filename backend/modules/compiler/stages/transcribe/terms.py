"""Second transcription pass: fix near-miss spellings of the playlist's own technical terms.

Speech recognition spells a rare word differently from one lecture to the next
("Dijkstra", "Dykstra"). Words the playlist says often are taken as its vocabulary;
a word that is rare, close in edit distance to one of them, and much less frequent is
taken as a misspelling of it. Plain edit distance, no dictionary, so the rules are
conservative and every correction is logged for review:

- terms: at least `min_count` occurrences, `min_len` letters, not a stopword
- a candidate misspelling occurs at most `max_rare` times and `ratio` times less often
- distance at most 1 for terms up to 7 letters, 2 for longer ones
- same first letter, and not just a suffix away (arrays, sorted, nodes stay as they are)
- never a real English word (english_words.txt): auto captions mishear names and terms
  ("copila", "clayon"), while a rare English word ("thought", "margins") is just rare
- words in `protected` are never changed
"""
from __future__ import annotations
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from contracts import Transcript

# no apostrophes: "Dijkstra's" counts as "Dijkstra", so the possessive is never "fixed"
WORD = re.compile(r"[A-Za-z][A-Za-z-]*[A-Za-z]|[A-Za-z]")

STOPWORDS = set("""
a about above after again against all also always am an and any are around as at back
be because been before being below between both but by can cannot could did do does
doing done down during each even every few first for from further get gets getting go
goes going gone good got had has have having he her here hers herself him himself his
how however i if in into is it its itself just know last let like look looking made
make makes making many may me might more most much must my myself need new next no
nor not now of off often on once one only or other our ours ourselves out over own
point put really right said same say see she should show so some something still
such sure take than that the their theirs them themselves then there these they
thing things think this those through time to today too two under until up
upon us use used uses using very want was way we well were what when where whether
which while who whom why will with within without would yes yet you your yours
yourself yourselves okay going gonna wanna actually basically example another
because called means mean three four five second third whatever
""".split())

# English endings: two words that differ only here are forms of one word, not a typo
SUFFIXES = ("", "e", "s", "es", "ed", "d", "ing", "er", "ers", "ly", "al", "ally", "ive", "ively",
            "ion", "ions", "ation", "ations", "ity", "ize", "ized", "ise", "ised", "ment",
            "ments", "or", "ors", "ic", "ical", "ics", "y", "ies", "ied", "ence", "ent",
            "ently", "ance", "ant", "ancy", "ency", "ness")


def edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Levenshtein distance, or some value above `limit` once it must exceed it."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


@lru_cache(maxsize=1)
def english_words() -> frozenset[str]:
    text = Path(__file__).with_name("english_words.txt").read_text(encoding="utf-8")
    return frozenset(w for w in text.split() if not w.startswith("#"))


def _strip(word: str) -> set[str]:
    return {word[:len(word) - len(s)] for s in SUFFIXES
            if word.endswith(s) and len(word) - len(s) >= 3}


def _stems(word: str) -> set[str]:
    """Stems with one or two endings removed: dependents -> dependent -> depend."""
    one = _strip(word)
    return one | {stem for w in one for stem in _strip(w)}


def _inflection(a: str, b: str) -> bool:
    """recursive/recursion, array/arrays, sorted/sorting: same stem, different ending."""
    return bool(_stems(a) & _stems(b))


def find_corrections(transcripts: list[Transcript], min_count: int = 4, min_len: int = 6,
                     max_rare: int = 2, ratio: float = 4.0,
                     protected: tuple[str, ...] = (), skip_english: bool = True) -> dict[str, str]:
    """Map of misspelling -> term, both lower case, from counts across the playlist."""
    counts = Counter(w.lower() for t in transcripts for c in t.chunks for w in WORD.findall(c.text))
    keep = {p.lower() for p in protected} | (english_words() if skip_english else set())
    terms = [w for w, n in counts.items()
             if n >= min_count and len(w) >= min_len and w not in STOPWORDS]
    fixes: dict[str, str] = {}
    for word, n in counts.items():
        if n > max_rare or len(word) < min_len or word in keep or word in STOPWORDS:
            continue
        best = None
        for term in terms:
            if term == word or term[0] != word[0] or counts[term] < ratio * n:
                continue
            limit = 1 if len(term) <= 7 else 2
            d = edit_distance(word, term, limit)
            if d > limit or _inflection(word, term):
                continue
            if best is None or (d, -counts[term]) < (best[0], -counts[best[1]]):
                best = (d, term)
        if best:
            fixes[word] = best[1]
    return fixes


def _match_case(original: str, term: str) -> str:
    if original.isupper() and len(original) > 1:
        return term.upper()
    if original[0].isupper():
        return term[0].upper() + term[1:]
    return term


def apply_corrections(transcripts: list[Transcript], fixes: dict[str, str]):
    """Fixed copies of the transcripts and one log record per corrected occurrence."""
    if not fixes:
        return transcripts, []
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(fixes, key=len, reverse=True))
                         + r")\b", re.I)
    log, out = [], []
    for t in transcripts:
        chunks = []
        for c in t.chunks:
            def swap(m, c=c):
                new = _match_case(m.group(0), fixes[m.group(0).lower()])
                log.append({"video_id": t.video_id, "time": c.start, "from": m.group(0), "to": new})
                return new
            chunks.append(c.model_copy(update={"text": pattern.sub(swap, c.text)}))
        out.append(t.model_copy(update={"chunks": chunks}))
    return out, log
