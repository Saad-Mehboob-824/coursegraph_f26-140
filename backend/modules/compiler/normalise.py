"""Concept names: one canonical spelling per idea.

Pure string rules, no model, so the same name always normalises the same way:
lower case, hyphens and slashes to spaces, punctuation stripped (apostrophes, + and #
survive: "kendall's tau", "c++"), leading articles dropped, the last word singularised by
rule with an exception list, whitespace collapsed. Stems (a light suffix stripper) give
the token sets that merge.canonical compares.
"""
from __future__ import annotations
import re

ARTICLES = ("the", "a", "an")
# words whose plural-looking ending is not a plural, or whose singular the rules get wrong
UNCOUNTABLE = {
    "analysis", "basis", "hypothesis", "thesis", "axis", "crisis", "series", "species",
    "process", "class", "address", "access", "bias", "status", "radius", "corpus", "focus",
    "data", "news", "physics", "mathematics", "statistics", "heuristics", "graphics",
    "dynamics", "semantics", "genetics", "kurtosis", "chess", "loss", "boss", "lens",
    "canvas", "atlas", "alias", "bus", "plus", "minus", "modulus", "calculus", "stress",
    "mass", "glass", "pass", "compass", "virus", "consensus", "syllabus", "nucleus",
}
IRREGULAR = {
    "matrices": "matrix", "vertices": "vertex", "indices": "index", "children": "child",
    "criteria": "criterion", "phenomena": "phenomenon", "media": "medium", "schemata": "schema",
    "automata": "automaton", "axes": "axis", "hypotheses": "hypothesis", "analyses": "analysis",
    "theses": "thesis", "bases": "basis", "crises": "crisis", "radii": "radius", "foci": "focus",
    "corpora": "corpus", "minima": "minimum", "maxima": "maximum", "optima": "optimum",
    "quanta": "quantum", "strata": "stratum", "nuclei": "nucleus", "moduli": "modulus",
    "lemmata": "lemma", "feet": "foot", "mice": "mouse", "people": "person", "men": "man",
    "women": "woman", "leaves": "leaf", "halves": "half", "shelves": "shelf", "knives": "knife",
    "lives": "life", "taxes": "tax", "queues": "queue", "values": "value", "trees": "tree",
    "degrees": "degree", "trues": "true",
}
# light stemmer endings, longest first; stems are only compared to each other
STEM_SUFFIXES = ("ational", "ization", "isation", "fulness", "ousness", "iveness", "ations",
                 "ation", "ement", "ments", "ingly", "ness", "ally", "ible", "able", "ment",
                 "ions", "ious", "ized", "ised", "izes", "ises", "ings", "ers", "ion", "ive",
                 "ing", "ize", "ise", "ity", "ies", "ied", "ous", "ful", "ers", "est", "ed",
                 "er", "ly", "al", "es", "s")
KEEP = "'+#"
_SPLIT = re.compile(r"[\s_/\\|,;:()\[\]{}]+")


def singular(word: str) -> str:
    """The singular of one lower-case word, by rule. Words shorter than four letters,
    uncountables and words ending in -ss, -us, -is stay as they are."""
    if word in IRREGULAR:
        return IRREGULAR[word]
    if len(word) < 4 or word in UNCOUNTABLE or not word.endswith("s"):
        return word
    if word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("xes", "sses", "shes", "ches", "zes")):
        return word[:-2]
    if word.endswith("oes") and len(word) > 4:
        return word[:-2]
    if word.endswith("ves") and len(word) > 4:
        return word[:-3] + "f"
    if word.endswith("es") and word[-3] in "aeiou":      # queues, trees, values -> drop s only
        return word[:-1]
    return word[:-1]


def tokens(name: str) -> list[str]:
    """Lower-case words of a name, punctuation stripped except ' + #, articles removed."""
    text = name.lower().replace("-", " ").replace("–", " ")
    words = []
    for raw in _SPLIT.split(text):
        w = "".join(ch for ch in raw if ch.isalnum() or ch in KEEP)
        w = w.strip("'")
        if w:
            words.append(w)
    while words and words[0] in ARTICLES:
        words.pop(0)
    return words


def canonical(name: str) -> str:
    """One canonical spelling: tokens() with the last word singularised. Possessives are
    left alone ("kendall's tau"), plurals of each word are not touched except the last."""
    words = tokens(name)
    if not words:
        return ""
    if "'" not in words[-1]:
        words[-1] = singular(words[-1])
    return " ".join(words)


def slug(name: str) -> str:
    """The concept id for a canonical name: letters, digits and underscores only."""
    s = re.sub(r"[^a-z0-9]+", "_", canonical(name)).strip("_")
    return s or "concept"


def stem(word: str) -> str:
    """A crude stem that only serves equality tests between stems."""
    w = singular(word)
    for suffix in STEM_SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            w = w[:-len(suffix)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def stem_set(name: str) -> frozenset[str]:
    return frozenset(stem(w) for w in tokens(name))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def head(name: str) -> str:
    """The head noun's stem: the last word of the name."""
    words = tokens(name)
    return stem(words[-1]) if words else ""


def is_vague(name: str, vague: set[str]) -> bool:
    words = tokens(name)
    return not words or all(w in vague for w in words)
