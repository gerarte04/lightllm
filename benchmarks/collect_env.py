#!/usr/bin/env python3
"""Collect environment metadata for reproducibility into <out>/raw/env.json.

Usage: python benchmarks/collect_env.py --model Qwen/Qwen3-8B --dtype bfloat16 --out out/raw
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import git_commit, git_dirty, out_root, save_json, utc_now


def run(cmd: list[str]) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=30).strip()
    except Exception:
        return None


def version(module: str) -> str | None:
    try:
        return __import__(module).__version__
    except Exception:
        return None


def gpu_info() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False}
    fields = run([smi, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"])
    if not fields:
        return {"available": False}
    name, mem, driver, cap = [f.strip() for f in fields.splitlines()[0].split(",")]
    return {"available": True, "name": name, "vram_mb": int(mem.split()[0]), "driver": driver,
            "compute_capability": cap}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-kv-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-seqs", type=int, default=128)
    parser.add_argument("--out", default=str(out_root() / "raw"))
    args = parser.parse_args()

    import torch
    env = {
        "date": utc_now(), "hostname": platform.node(), "platform": platform.platform(),
        "python": sys.version.split()[0], "python_executable": sys.executable,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "vllm": version("vllm"), "transformers": version("transformers"),
        "safetensors": version("safetensors"), "numpy": version("numpy"),
        "matplotlib": version("matplotlib"), "fastapi": version("fastapi"),
        "cpu": run(["sh", "-c", "lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: //'"
                     " || sysctl -n machdep.cpu.brand_string"]) or platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "gpu": gpu_info(),
        "model": args.model, "dtype": args.dtype, "block_size": args.block_size, "seed": args.seed,
        "max_kv_tokens": args.max_kv_tokens, "max_model_len": args.max_model_len, "max_seqs": args.max_seqs,
        "git_commit": git_commit(), "git_dirty": git_dirty(),
    }
    path = save_json(Path(args.out) / "env.json", env)
    print(f"[env] written {path}: {env['gpu'].get('name', 'no GPU')} | torch {env['torch']} | "
          f"cuda {env['cuda']} | vllm {env['vllm']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
