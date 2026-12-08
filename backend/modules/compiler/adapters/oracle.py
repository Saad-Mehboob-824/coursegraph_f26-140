"""An LLM stand-in that answers from a table of real mentions.

The table is what a real v1 run of Qwen3-8B returned for a course (concept names, quotes,
roles and times per video), recorded in fixtures/courses/<course>/mentions.json. For an
extraction prompt the oracle finds the table's quotes inside the transcript lines it was
shown and replies with them in v1.1's schema; for a roles prompt it labels by quote; for a
same-concept prompt it answers from spelling and a small table of known pairs.

It is deterministic, needs no model, and exercises the same parsing, validation and
location code as a real reply, so the whole pipeline can be tested offline on real
transcripts and real model output. It is not a model: it cannot name a concept the real
run did not name.
"""
from __future__ import annotations
import json
import re
from collections import Counter
from pathlib import Path
from modules.compiler.models import ROOT
from modules.compiler.normalise import canonical, stem_set, tokens
from modules.compiler.textmatch import locate

LINE = re.compile(r"^\[L(\d+) [\d:.]+\] (.*)$")
KIND_HEADS = {
    "data_structure": {"list", "array", "tree", "heap", "queue", "stack", "table", "graph", "node",
                       "pointer", "map", "set", "vector", "matrix", "string", "deque", "hash",
                       "trie", "linked", "record", "struct", "object", "buffer", "index"},
    "algorithm": {"sort", "search", "traversal", "algorithm", "recursion", "iteration", "dijkstra",
                  "bfs", "dfs", "merge", "partition", "insertion", "deletion", "addition",
                  "multiplication", "arithmetic", "loop", "procedure"},
    "technique": {"method", "technique", "approach", "strategy", "fitting", "sampling", "estimation",
                  "regression", "inference", "modeling", "modelling", "simulation", "transformation",
                  "prediction", "test", "testing", "optimization", "optimisation"},
    "property": {"complexity", "time", "stability", "stationarity", "dependence", "independence",
                 "order", "efficiency", "symmetry", "monotonicity", "convergence", "bound"},
    "notation": {"notation", "theta", "omega", "symbol", "syntax"},
    "tool": {"jupyter", "python", "library", "notebook", "package", "compiler", "ide", "numpy",
             "pandas", "matlab", "r", "scipy", "software", "program"},
    "math": {"distribution", "function", "theorem", "coefficient", "correlation", "copula",
             "probability", "variable", "polynomial", "exponent", "derivative", "integral",
             "metric", "measure", "tau", "rho", "density", "likelihood", "estimator", "moment",
             "variance", "covariance", "mean", "sum", "product", "equation", "term", "degree",
             "vine", "marginal", "joint", "cdf", "pdf", "series", "model", "parameter"},
}


def guess_kind(name: str) -> str:
    words = tokens(name)
    for w in reversed(words):
        for kind, heads in KIND_HEADS.items():
            if w in heads or w.rstrip("s") in heads:
                return kind
    return "other"


class OracleBackend:
    def __init__(self, fixture: str | Path = "", **_):
        path = Path(fixture) if fixture else None
        if path is None or not (path.is_absolute() or path.exists()):
            path = ROOT / (str(path) if path else "fixtures/courses/neso_linked_list/mentions.json")
        if not path.exists():
            raise FileNotFoundError(f"oracle: no mentions table at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.path = path
        self.mentions: list[dict] = data["mentions"]
        self.same: dict[str, str] = data.get("same", {})
        self.by_video: dict[str, list[dict]] = {}
        for m in self.mentions:
            self.by_video.setdefault(m["video_id"], []).append(m)
        self.counts = Counter(canonical(m["concept"]) for m in self.mentions)
        self.calls = 0

    def chat(self, system: str, user: str, max_new_tokens: int = 1024) -> str:
        self.calls += 1
        task = re.search(r"^TASK: (\w+)", user, re.M)
        kind = task.group(1) if task else "extract"
        if kind == "extract":
            return self._extract(user)
        if kind == "roles":
            return self._roles(user)
        if kind == "same_concept":
            return self._same(user)
        return "{}"

    def _lines(self, user: str) -> list[tuple[int, str]]:
        body = user.rsplit("Transcript:\n", 1)[-1]
        out = []
        for raw in body.splitlines():
            m = LINE.match(raw.strip())
            if m:
                out.append((int(m.group(1)), m.group(2)))
        return out

    def _extract(self, user: str) -> str:
        video = re.search(r"^VIDEO: (\S+)", user, re.M)
        lines = self._lines(user)
        if not video or not lines:
            return json.dumps({"concepts": []})
        text = " ".join(t for _, t in lines)
        # where each line starts in the joined text
        starts, pos = [], 0
        for _, t in lines:
            starts.append(pos)
            pos += len(t) + 1
        seen, concepts = set(), []
        for m in self.by_video.get(video.group(1), []):
            hit = locate(m["quote"], text, min_ratio=0.85)
            if hit is None:
                continue
            a, b, _ = hit
            n = max(i for i, s in enumerate(starts) if s <= a)
            line_n, line_text = lines[n]
            quote = text[a:b]           # may run into the next line; extract.llm handles that
            name = m["concept"]
            canon = canonical(name)
            if (canon, line_n) in seen or not canon:
                continue
            seen.add((canon, line_n))
            role = m.get("role") or "use"
            if str(m.get("role_source", "llm")).startswith("cue"):
                role = "use"            # v1's cue rule, not the model, chose it: do not replay it
            count = self.counts[canon]
            if role == "teach":
                importance = 3 if count >= 3 else 2
            else:
                importance = 2 if count >= 5 else 1
            definition = ""
            if role == "teach":
                words = line_text.split()
                definition = " ".join(words[:20]).rstrip(",;:") + ("" if len(words) <= 20 else " ...")
            concepts.append({"name": name, "canonical": canon, "kind": guess_kind(name), "role": role,
                             "importance": importance, "quote": quote[:400], "line": line_n,
                             "definition": definition[:400]})
        return json.dumps({"concepts": concepts}, ensure_ascii=False)

    def _roles(self, user: str) -> str:
        labels = []
        for m in re.finditer(r'^(\d+)\. (.+?): "(.*)"$', user, re.M):
            n, concept, quote = int(m.group(1)), m.group(2), m.group(3)
            role = "use"
            for t in self.mentions:
                if canonical(t["concept"]) == canonical(concept) and (
                        t["quote"].startswith(quote[:30]) or quote.startswith(t["quote"][:30])):
                    role = t.get("role") or "use"
                    break
            labels.append({"n": n, "role": role})
        return json.dumps({"labels": labels})

    def _same(self, user: str) -> str:
        a = re.search(r"^A: (.+)$", user, re.M)
        b = re.search(r"^B: (.+)$", user, re.M)
        if not a or not b:
            return json.dumps({"relation": "different", "reason": "unreadable prompt"})
        ca, cb = canonical(a.group(1)), canonical(b.group(1))
        key = "|".join(sorted([ca, cb]))
        if ca == cb:
            return json.dumps({"relation": "same", "reason": "same spelling"})
        if key in self.same:
            return json.dumps({"relation": self.same[key], "reason": "known pair"})
        sa, sb = stem_set(ca), stem_set(cb)
        if sa and sb and (sa <= sb or sb <= sa):
            return json.dumps({"relation": "specialisation", "reason": "one name extends the other"})
        return json.dumps({"relation": "different", "reason": "no evidence they are the same"})
