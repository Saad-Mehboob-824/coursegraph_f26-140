"""Fetch every model a pipeline config names into models/, so later runs work offline.

    python scripts/download_models.py                        # configs/pipeline.remote.yaml
    python scripts/download_models.py --config configs/pipeline.remote.yaml --verify
    python scripts/download_models.py --verify               # also load each model once

Run it a second time with HF_HUB_OFFLINE=1 (and --verify) to prove that nothing needs
the network any more. Models served by the lab GPU API (backend: remote) are not
downloaded: the script checks that the API offers them, and --verify loads the model there
and asks it one question.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.compiler import ModelSpec, model_path, required_models  # noqa: E402



def folder_size_mb(path: str) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def check_remote(spec: ModelSpec, verify: bool) -> str:
    from modules.compiler.gpu_api import GpuApi, GpuUnavailable   # tooling may reach in
    try:
        api = GpuApi()
        offered = api.config().get("llm_models", [])
        if spec.name not in offered:
            return f"NOT offered by the lab API (it has {offered})"
        if not verify:
            return f"offered by the lab API (loaded now: {api.status().get('llm_loaded')})"
        from modules.compiler.adapters.llm import get_client
        reply = get_client({"backend": "remote", "model": spec.name, "cache": False}).chat(
            "Reply with JSON only.", 'Reply with {"ok": true}')
        return f"loaded on the lab GPU, replied {reply.strip()!r}"
    except GpuUnavailable as e:
        return f"lab API unreachable ({e})"


def verify(spec: ModelSpec, path: str) -> str:
    """Load the model from its local folder and run it once on a tiny input."""
    if spec.kind == "whisper":
        import numpy as np
        from faster_whisper import WhisperModel
        model = WhisperModel(path, device="cpu", compute_type="int8")
        list(model.transcribe(np.zeros(16000, dtype=np.float32))[0])
        return "transcribed 1 s of silence"
    if spec.kind == "sentence":
        from sentence_transformers import SentenceTransformer
        vec = SentenceTransformer(path, device="cpu").encode(["a linked list is a chain of nodes"])
        return f"embedding of size {vec.shape[1]}"
    return "skipped"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append",
                   help="pipeline config (repeatable); default configs/pipeline.remote.yaml")
    p.add_argument("--verify", action="store_true", help="load each model and run it once")
    a = p.parse_args(argv)
    configs = a.config or [str(ROOT / "configs" / "pipeline.remote.yaml")]
    specs: list[ModelSpec] = []
    for c in configs:
        specs += [s for s in required_models(c) if s not in specs]
    print(f"{len(specs)} models; offline={os.getenv('HF_HUB_OFFLINE', '0')}")
    failed = 0
    for spec in specs:
        t0 = time.perf_counter()
        try:
            if spec.kind == "remote":
                print(f"  {spec.kind:8s} {spec.name}: {check_remote(spec, a.verify)}")
                continue
            path = model_path(spec)
            line = f"  {spec.kind:8s} {spec.name}: {folder_size_mb(path):,.0f} MB in {path}"
            if a.verify:
                line += f"; {verify(spec, path)}"
            print(f"{line} ({time.perf_counter() - t0:.1f} s)")
        except Exception as e:   # report every model, then fail at the end
            failed += 1
            print(f"  {spec.kind:8s} {spec.name}: FAILED {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
