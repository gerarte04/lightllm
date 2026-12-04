"""Shared helpers of the benchmark modules: paths, seeds, engine construction, VRAM, JSON."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_ENV = "LIGHTLLM_OUT"

# config name -> (batching_mode, kv_cache_mode); the order is the ablation order.
CONFIGS = {
    "static_contiguous": ("static", "contiguous"),
    "cb_contiguous": ("continuous", "contiguous"),
    "cb_paged": ("continuous", "paged"),
}
CONFIG_LABELS = {
    "static_contiguous": "Static Batching + Contiguous KV-cache",
    "cb_contiguous": "Continuous Batching + Contiguous KV-cache",
    "cb_paged": "Continuous Batching + Paged KV-cache",
    "vllm": "vLLM (reference)",
}
MB = 10 ** 6


def out_root(override: str | os.PathLike | None = None) -> Path:
    """Root of the results directory (default: <repo>/out, override with --out or LIGHTLLM_OUT)."""
    root = override or os.environ.get(OUT_ENV) or REPO_ROOT / "out"
    return Path(root).resolve()


def save_json(path: str | Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)
    return path


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def set_seed(seed: int) -> random.Random:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    return random.Random(seed)


def mb(num_bytes) -> float | None:
    return None if num_bytes is None else num_bytes / MB


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def git_dirty() -> bool | None:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        return None


# --- torch / device helpers ---------------------------------------------------
def resolve_dtype(arg: str):
    """'auto' = bfloat16 on cuda, float32 elsewhere (cpu has no fast bf16 path for the whole model)."""
    import torch
    from core.device import resolve_device
    if arg == "auto":
        return torch.bfloat16 if resolve_device(None).type == "cuda" else torch.float32
    return getattr(torch, arg)


def sync(device) -> None:
    import torch
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_vram_bytes(device):
    """torch peak allocated bytes on the device (None where the backend reports nothing)."""
    import torch
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device)
    if kind == "mps" and torch.backends.mps.is_available():
        return torch.mps.max_memory_allocated() if hasattr(torch.mps, "max_memory_allocated") else None
    return None


def reset_peak_vram(device) -> None:
    import torch
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    elif kind == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        pass  # mps exposes no peak reset


def free_engine(engine) -> None:
    """Drop an engine's KV pool and return its memory to the allocator."""
    import gc
    runner = getattr(engine, "runner", None)
    if runner is not None:
        runner.cache.k_cache = runner.cache.v_cache = None
    del engine
    gc.collect()
    if resolve_device_cached().type == "cuda":
        import torch
        torch.cuda.empty_cache()


def resolve_device_cached():
    from core.device import resolve_device
    return resolve_device(None)


def random_token_ids(rng: random.Random, n: int, vocab_size: int, lo: int = 1000) -> list[int]:
    """Random ids that avoid the low special-token region of the vocab."""
    hi = max(lo + 1, vocab_size - 1000)
    return [rng.randrange(lo, hi) for _ in range(n)]


# --- model / engine helpers ---------------------------------------------------
def load_engine_model(model_id: str, dtype: str, device: str | None):
    from core.api import load_model
    return load_model(model_id, device=device, dtype=dtype)


def engine_kwargs(name: str, **overrides) -> dict:
    """make_engine kwargs of a named config (CONFIGS)."""
    batching, kv = CONFIGS[name]
    kwargs = dict(batching_mode=batching, kv_cache_mode=kv)
    kwargs.update(overrides)
    return kwargs


def make_named_engine(model, name: str, **overrides):
    from core.engine import make_engine
    return make_engine(model, **engine_kwargs(name, **overrides))


def model_param_bytes(model) -> int:
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    return total


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
