"""Which concept a mention belongs to, after merge: by its canonical name, its surface
name, or either normalised, looked up in the concepts' names and aliases."""
from __future__ import annotations
from contracts import Concept, Mention
from modules.compiler.normalise import canonical


def alias_map(concepts: list[Concept]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in concepts:
        for form in [c.name, *c.aliases]:
            k = canonical(form)
            if k and k not in out:
                out[k] = c.id
    return out


def resolve(m: Mention, amap: dict[str, str]) -> str | None:
    for form in (m.canonical, m.concept_name):
        k = canonical(form)
        if k in amap:
            return amap[k]
    return None
