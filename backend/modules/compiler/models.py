"""Where models are stored and which device they run on.

Every plug that loads a model goes through here, so the same code runs on the CPU-only
PC and on the lab GPU, and a second run never downloads again. Model files live in
models/ (git-ignored); scripts/download_models.py fetches them ahead of time. A plug
that needs a model lists it with a `models(params)` classmethod, so the download script
reads the same defaults the plug uses.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))
CACHE_DIR = Path(os.getenv("CACHE_DIR", str(ROOT / "cache")))
HF_DIR = MODELS_DIR / "hf"

# Windows without developer mode cannot make symlinks; the hub copies files instead.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Only the files each kind of model needs. Hub repos also carry ONNX, OpenVINO, TF and
# old .bin copies of the weights, several times the size of what we load.
SENTENCE_FILES = ("*.json", "*.txt", "model.safetensors", "1_Pooling/*", "2_Normalize/*")


@dataclass(frozen=True)
class ModelSpec:
    kind: str       # whisper | sentence (stored in models/) | remote (served by the lab API)
    name: str       # whisper size or repo, Hugging Face repo id, or lab API model key

    @property
    def repo(self) -> str:
        if self.kind == "sentence" and "/" not in self.name:
            return f"sentence-transformers/{self.name}"
        return self.name


def pick_device(requested: str | None = "auto") -> str:
    """`cuda` when a GPU is visible, else `cpu`, unless the config names one."""
    if requested and requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def offline() -> bool:
    return os.getenv("HF_HUB_OFFLINE", "0").lower() not in ("0", "", "false", "no")


def _local_first(fetch, what: str) -> str:
    try:
        return fetch(local_files_only=True)
    except Exception:
        if offline():
            raise RuntimeError(f"{what} is not in {MODELS_DIR}; run scripts/download_models.py "
                               "once with network access") from None
        return fetch(local_files_only=False)


def model_path(spec: ModelSpec) -> str:
    """Local folder holding the model, downloading it into models/ the first time."""
    if os.path.isdir(spec.name):
        return spec.name
    if spec.kind == "whisper":
        from faster_whisper import download_model
        return _local_first(lambda **kw: download_model(spec.name, cache_dir=str(HF_DIR), **kw),
                            f"whisper {spec.name}")
    if spec.kind == "sentence":
        from huggingface_hub import snapshot_download
        allow = list(SENTENCE_FILES)
        return _local_first(lambda **kw: snapshot_download(spec.repo, cache_dir=str(HF_DIR),
                                                           allow_patterns=allow, **kw),
                            spec.repo)
    raise ValueError(f"{spec.kind} models are not stored in models/")


def required_models(config_path) -> list[ModelSpec]:
    """Every model the plugs in a config file will load, with their params applied."""
    from modules.compiler.pipeline import load_config, stage_entries
    from modules.compiler.stage import REGISTRY, get_stage
    get_stage("edges.evidence")                      # registers every plug
    out: list[ModelSpec] = []
    for name, params in stage_entries(load_config(config_path)):
        cls = REGISTRY.get(name)
        if cls is None or not hasattr(cls, "models"):
            continue
        for spec in cls.models(params):
            if spec not in out:
                out.append(spec)
    return out
