"""One concept per idea: normalise names, merge spellings and synonyms, drop noise, and
decide where each concept is taught.

1. Every mention's canonical name (the LLM's, else its surface name) goes through
   normalise.canonical: lower case, hyphens to spaces, articles off, last word singular.
2. Groups are joined (union-find) when
   - two canonical names have the same stem set ("sorting" / "sort", "generator
     functions" / "generator function"),
   - one name only adds generic words to the other ("polynomial expression" /
     "polynomial", "big o notation" / "big o"); a name that adds any other word
     ("null pointer" / "pointer", "singly linked list" / "linked list") is a special case
     and is never merged, whatever the LLM says (logged in `merge.kept_apart`),
   - their stem sets overlap by at least `merge_similarity` (0.75) and share the head
     noun,
   - one surface form was given both canonical names by the LLM and they overlap by at
     least half,
   - optionally (`confirm: true`) the LLM says a borderline pair (stem overlap of at
     least 0.5, neither name contained in the other) is the "same" concept;
     "specialisation" and "different" stay apart.
3. A group is kept when it has at least `min_mentions` mentions (2), or it is in `keep`
   (names that must survive), or, with `keep_single_main_topic: true`, it has one teach
   mention of importance 3 (off by default: the real model rates too much a main topic);
   a group that is never
   taught needs `min_hidden_mentions` (3), since a "hidden prerequisite" seen twice is
   usually noise. Dropped groups go to the side artifact `merge.dropped` with the reason;
   kept groups' members and aliases go to `merge.groups`.
4. taught = at least one teach mention. The teaching segment is the one with the highest
   teach score (sum of teach importances plus half the other mentions there); ties go
   to the earliest segment in course order. taught_at is the time of the strongest teach
   mention in it; the definition comes from that mention.

Params: min_mentions (2), min_hidden_mentions (3), merge_similarity (0.75), confirm (false),
keep ([]), backend/model/... for confirm (adapters/llm.py).
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from pydantic import BaseModel
from contracts import Concept, ConceptKind, Mention, Role, Segment, Video
from modules.compiler.adapters import llm
from modules.compiler.normalise import canonical, head, jaccard, slug, stem, stem_set
from modules.compiler.stage import PipelineContext, register

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "same_concept.txt"
# words that add nothing when tacked onto a concept name: "polynomial expression" is the
# polynomial, "big o notation" is big o. Any other added word names a special case.
GENERIC_TAILS = frozenset(stem(w) for w in (
    "notation", "function", "expression", "structure", "variable", "representation", "operation",
    "method", "algorithm", "value", "part", "field", "data", "statement", "construct", "concept",
    "technique", "process", "procedure", "object", "type"))


class SameReply(BaseModel):
    relation: str
    reason: str = ""


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # the lexically smaller root wins, so the result does not depend on order
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def mention_key(m: Mention) -> str:
    return canonical(m.canonical) or canonical(m.concept_name)


def segment_order(segments: list[Segment], videos: list[Video]) -> dict[str, tuple[int, float]]:
    position = {v.id: v.position for v in videos}
    return {s.id: (position.get(s.video_id, 0), s.start) for s in segments}


@register
class CanonicalMerge:
    name = "merge.canonical"
    needs = ("mentions", "segments", "videos")
    produces = "concepts"

    @classmethod
    def models(cls, params):
        return llm.llm_models(params) if params.get("confirm") else []

    def run(self, ctx: PipelineContext, mentions, segments, videos):
        p = ctx.params
        min_mentions = int(p.get("min_mentions", 2))
        min_hidden = int(p.get("min_hidden_mentions", 3))
        keep_main = bool(p.get("keep_single_main_topic", False))
        similarity = float(p.get("merge_similarity", 0.75))
        keep = {canonical(k) for k in p.get("keep", [])}
        order = segment_order(segments, videos)
        position = {v.id: v.position for v in videos}
        video_of = {s.id: s.video_id for s in segments}

        keys = sorted({mention_key(m) for m in mentions if mention_key(m)})
        uf = UnionFind(keys)
        joins: list[dict] = []
        stems = {k: stem_set(k) for k in keys}
        heads = {k: head(k) for k in keys}

        # 2a. same stem set; 2b. high overlap with the same head noun
        by_stems: dict[frozenset, list[str]] = defaultdict(list)
        for k in keys:
            by_stems[stems[k]].append(k)
        for group in by_stems.values():
            for other in group[1:]:
                uf.union(group[0], other)
                joins.append({"a": group[0], "b": other, "why": "same stems"})
        borderline: list[tuple[str, str, float]] = []
        apart: list[dict] = []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if uf.find(a) == uf.find(b):
                    continue
                j = jaccard(stems[a], stems[b])
                small, big = sorted((stems[a], stems[b]), key=len)
                if small < big:
                    # one name only adds words to the other: the same concept when the added
                    # words are generic, otherwise a special case that stays its own concept
                    if (big - small) <= GENERIC_TAILS:
                        uf.union(a, b)
                        joins.append({"a": a, "b": b, "why": "one adds only a generic word"})
                    else:
                        apart.append({"a": a, "b": b, "why": "one is a special case of the other"})
                elif j >= similarity and heads[a] == heads[b]:
                    uf.union(a, b)
                    joins.append({"a": a, "b": b, "why": f"overlap {j:.2f}, same head"})
                elif j >= 0.5:
                    borderline.append((a, b, j))

        # 2c. the LLM gave one surface form two canonical names
        surface_keys: dict[str, set[str]] = defaultdict(set)
        for m in mentions:
            surface = canonical(m.concept_name)
            k = mention_key(m)
            if surface and k:
                surface_keys[surface].add(k)
        for surface, ks in surface_keys.items():
            ks = sorted(ks)
            for other in ks[1:]:
                if uf.find(ks[0]) != uf.find(other) and jaccard(stems[ks[0]], stems[other]) >= 0.5:
                    uf.union(ks[0], other)
                    joins.append({"a": ks[0], "b": other, "why": f"both canonical for '{surface}'"})

        # 2d. optional LLM confirmation of borderline pairs
        confirmed = []
        if p.get("confirm") and borderline:
            client = llm.get_client(p)
            template = PROMPT.read_text(encoding="utf-8")
            quote_of = {}
            for m in mentions:
                quote_of.setdefault(mention_key(m), m.quote)
            for a, b, j in sorted(borderline):
                if uf.find(a) == uf.find(b):
                    continue
                prompt = (template.replace("{{a}}", a).replace("{{b}}", b)
                          .replace("{{quote_a}}", quote_of.get(a, "")).replace("{{quote_b}}", quote_of.get(b, "")))
                reply, _ = llm.ask_json(client, prompt, SameReply, ctx.info, what=f"same? {a} / {b}")
                verdict = reply.relation.strip().lower() if reply else "unknown"
                confirmed.append({"a": a, "b": b, "overlap": round(j, 2), "relation": verdict,
                                  "reason": reply.reason if reply else ""})
                if verdict == "same":
                    uf.union(a, b)
                    joins.append({"a": a, "b": b, "why": f"LLM: same ({reply.reason})"})
            ctx.info(f"{len(confirmed)} borderline pairs asked; "
                     f"{sum(1 for c in confirmed if c['relation'] == 'same')} merged")

        # 3. groups and their statistics
        members: dict[str, list[Mention]] = defaultdict(list)
        for m in mentions:
            k = mention_key(m)
            if k:
                members[uf.find(k)].append(m)
        concepts: list[Concept] = []
        groups_log: dict[str, dict] = {}
        dropped: list[dict] = []
        used_ids: set[str] = set()
        for root in sorted(members):
            ms = members[root]
            names = Counter(mention_key(m) for m in ms)
            taught_as = Counter(mention_key(m) for m in ms if m.role == Role.teach)
            # the name used when teaching it, then the most frequent, then the shortest
            name = sorted(names, key=lambda n: (-taught_as[n], -names[n], len(n), n))[0]
            aliases = sorted({canonical(m.concept_name) for m in ms} | set(names))
            aliases = [a for a in aliases if a and a != name]
            teach = [m for m in ms if m.role == Role.teach]
            importance = max(m.importance for m in ms)
            seg_ids = {m.segment_id for m in ms}
            reason = None
            if name in keep:
                pass
            elif len(ms) < min_mentions and not (keep_main and any(m.importance >= 3 for m in teach)):
                reason = f"{len(ms)} mention(s), below min_mentions {min_mentions}"
            elif not teach and len(ms) < min_hidden:
                reason = f"never taught and only {len(ms)} mention(s), below min_hidden_mentions {min_hidden}"
            if reason:
                dropped.append({"name": name, "aliases": aliases, "mentions": len(ms), "reason": reason,
                                "sample": ms[0].quote[:100]})
                continue
            # 4. where it is taught
            teaching_id, taught_at, definition = None, None, ""
            if teach:
                score: dict[str, float] = defaultdict(float)
                for m in ms:
                    score[m.segment_id] += m.importance if m.role == Role.teach else 0.5
                best = sorted(score, key=lambda s: (-score[s], order.get(s, (0, 0.0))))[0]
                strongest = sorted((m for m in teach if m.segment_id == best),
                                   key=lambda m: (-m.importance, m.time))[0]
                teaching_id, taught_at = best, strongest.time
                definition = strongest.definition or next((m.definition for m in teach if m.definition), "")
            kinds = Counter(m.kind for m in ms if m.kind != ConceptKind.other)
            kind = kinds.most_common(1)[0][0] if kinds else ConceptKind.other
            cid = slug(name)
            if cid in used_ids:
                n = 2
                while f"{cid}_{n}" in used_ids:
                    n += 1
                cid = f"{cid}_{n}"
            used_ids.add(cid)
            vid = video_of.get(teaching_id) if teaching_id else None
            concepts.append(Concept(
                id=cid, name=name, aliases=aliases, definition=definition, taught=bool(teach),
                teaching_segment_id=teaching_id, kind=kind, importance=importance,
                mention_count=len(ms), segment_count=len(seg_ids), teach_count=len(teach),
                unit=(position.get(vid, -1) + 1) if vid else 0, video_id=vid, taught_at=taught_at))
            groups_log[cid] = {"name": name, "aliases": aliases, "mentions": len(ms),
                               "members": sorted(names), "teach_segments": sorted({m.segment_id for m in teach}),
                               "teaching_segment": teaching_id}
        ctx.save("joins", joins)
        ctx.save("kept_apart", apart)
        ctx.save("groups", groups_log)
        ctx.save("dropped", dropped)
        if confirmed:
            ctx.save("confirmed", confirmed)
        hidden = [c.name for c in concepts if not c.taught]
        ctx.info(f"{len(keys)} canonical names -> {len(members)} groups ({len(joins)} joins); "
                 f"{len(concepts)} concepts kept, {len(dropped)} dropped; "
                 f"{len(hidden)} never taught: {hidden[:12]}{' ...' if len(hidden) > 12 else ''}")
        return concepts
