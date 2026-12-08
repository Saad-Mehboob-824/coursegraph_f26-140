"""Sentence embeddings behind one interface, with a model-free mode.

    sentence_transformers   MiniLM (all-MiniLM-L6-v2) from models/, as in v1
    hashing                 a deterministic bag-of-stems vector (no model, no download):
                            cosine similarity between neighbouring windows still drops
                            where the vocabulary changes, which is what the segmenter
                            needs, so the embedding segmenter can run in tests

Params: embedder (default sentence_transformers), model, device, dim (hashing, 512).
"""
from __future__ import annotations
import hashlib
import math
from typing import Protocol
import numpy as np
from modules.compiler.models import ModelSpec, model_path, pick_device
from modules.compiler.normalise import stem, tokens

DEFAULT_MODEL = "all-MiniLM-L6-v2"
STOP = set("""a an the and or of to in on for with is are was were be been it its this that these
those as at by from we you i he she they our your so if then than but not no do does did
can will would could should may might have has had what which who how when where there
here very just also into about over under out up down one two""".split())


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def describe(self) -> str: ...


_MODELS: dict[tuple, object] = {}


class SentenceTransformerEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", **_):
        self.model, self.device = model, pick_device(device)

    def embed(self, texts):
        from sentence_transformers import SentenceTransformer
        key = (self.model, self.device)
        if key not in _MODELS:
            _MODELS[key] = SentenceTransformer(model_path(ModelSpec("sentence", self.model)), device=self.device)
        return np.asarray(_MODELS[key].encode(texts, batch_size=32, normalize_embeddings=True,
                                              show_progress_bar=False))

    def describe(self):
        return f"{self.model} on {self.device}"


class HashingEmbedder:
    def __init__(self, dim: int = 512, **_):
        self.dim = int(dim)

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for w in tokens(text):
                if w in STOP or len(w) < 3:
                    continue
                s = stem(w)
                h = int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            norm = math.sqrt(float((out[i] ** 2).sum()))
            if norm:
                out[i] /= norm
        return out

    def describe(self):
        return f"hashing bag of stems ({self.dim} dims, no model)"


def get_embedder(params: dict) -> Embedder:
    kind = str(params.get("embedder", "sentence_transformers"))
    if kind == "hashing":
        return HashingEmbedder(dim=params.get("dim", 512))
    if kind == "sentence_transformers":
        return SentenceTransformerEmbedder(model=params.get("model", DEFAULT_MODEL),
                                           device=params.get("device", "auto"))
    raise ValueError(f"unknown embedder {kind!r}; choose sentence_transformers or hashing")


def embedder_models(params: dict) -> list[ModelSpec]:
    if str(params.get("embedder", "sentence_transformers")) == "hashing":
        return []
    return [ModelSpec("sentence", params.get("model", DEFAULT_MODEL))]
