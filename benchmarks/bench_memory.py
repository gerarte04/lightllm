#!/usr/bin/env python3
"""Memory & batch stress test: how many concurrent requests fit in one KV pool.

Closed-loop load (at most C requests in flight, a new one starts as soon as
one finishes) for a grid of concurrencies, driven through the engine's Python
API so that torch.cuda.OutOfMemoryError and the engine's KV-cache MemoryError
can be caught per concurrency point. Every request asks for max_tokens=1024
but is stopped at a random "real" length (emulated EOS), so the contiguous
cache reserves far more than is ever written.

Per concurrency point: used / allocated KV-cache memory (MB), KV-cache waste
%, peak VRAM (torch.cuda.max_memory_allocated) and output tok/s. Both cache
modes get a pool of exactly the same size (--kv-tokens).

A mode's grid stops at the first concurrency that the pool could not serve in
full, whatever way the mode reacts to it: a request that cannot be admitted
waits (kv_pool_exhausted), a paged sequence out of blocks raises (kv_cache_oom),
or the step runs out of VRAM (torch_cuda_oom).

Usage (normally through scripts/run_all_benchmarks.sh):
    python benchmarks/bench_memory.py --model Qwen/Qwen3-8B --dtype bfloat16 --kv-tokens 36864
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: import `benchmarks` and `core`

import argparse
import sys
import time
from collections import deque
from dataclasses import dataclass

import torch

from benchmarks.common import (CONFIG_LABELS, engine_kwargs, free_engine, load_engine_model,
                              mb, out_root, peak_vram_bytes, random_token_ids, reset_peak_vram,
                              resolve_dtype, save_json, set_seed, sync, utc_now)
from core.engine import make_engine
from core.sequence import SeqStatus


@dataclass
class Request:
    prompt_ids: list[int]
    target_len: int          # emulated EOS: the request is stopped after this many tokens


@dataclass
class Sample:
    steps: int = 0
    used_sum: int = 0
    alloc_sum: int = 0
    active_sum: int = 0
    used_peak: int = 0
    alloc_peak: int = 0
    active_peak: int = 0

    def add(self, stats: dict) -> None:
        if stats["active_requests"] == 0:
            return
        self.steps += 1
        self.used_sum += stats["used_tokens"]
        self.alloc_sum += stats["allocated_tokens_capacity"]
        self.active_sum += stats["active_requests"]
        self.used_peak = max(self.used_peak, stats["used_tokens"])
        self.alloc_peak = max(self.alloc_peak, stats["allocated_tokens_capacity"])
        self.active_peak = max(self.active_peak, stats["active_requests"])


def build_workload(rng, n: int, input_range, real_range, vocab: int, max_tokens: int) -> list[Request]:
    return [Request(random_token_ids(rng, rng.randint(*input_range), vocab),
                    min(rng.randint(*real_range), max_tokens)) for _ in range(n)]


def run_point(engine, concurrency: int, workload: list[Request], max_tokens: int) -> dict:
    """Closed loop with `concurrency` client slots; raises MemoryError / OutOfMemoryError."""
    pending = deque(workload)
    in_flight: dict[int, tuple[Request, object]] = {}   # seq_id -> (request, Sequence)
    sample = Sample()
    generated = 0
    idle_steps = 0
    device = engine.runner.device
    reset_peak_vram(device)

    def fill() -> None:
        while len(in_flight) < concurrency and pending:
            req = pending.popleft()
            seq = engine.add_request(req.prompt_ids, max_tokens=max_tokens, temperature=0.0,
                                     ignore_eos=True)
            in_flight[seq.seq_id] = (req, seq)

    fill()
    sync(device)
    started = time.perf_counter()
    while in_flight:
        # Emulate EOS one step ahead: the next token is the request's last, so the scheduler
        # finishes the sequence at exactly target_len tokens.
        for req, seq in in_flight.values():
            if seq.status is not SeqStatus.FINISHED and len(seq.output_ids) >= req.target_len - 1:
                seq.sampling.max_tokens = req.target_len
        fill()
        batch = engine.step()
        if batch is None:
            # Nothing could be scheduled although requests are in flight (admission deadlock).
            idle_steps += 1
            if idle_steps > 1000:
                raise RuntimeError("scheduler made no progress: requests in flight but nothing scheduled")
            continue
        idle_steps = 0
        stats = engine.get_memory_stats()
        sample.add(stats)
        # Continuous batching drops finished rows from `running` inside update(); static batching
        # keeps them until the whole batch ends. Track the Sequence objects themselves, not the list.
        for seq_id, (req, seq) in list(in_flight.items()):
            if seq.status is SeqStatus.FINISHED:
                in_flight.pop(seq_id)
                generated += len(seq.output_ids)
    sync(device)
    elapsed = time.perf_counter() - started
    bytes_per_token = engine.runner.cache.bytes_per_token
    n = max(sample.steps, 1)
    return {
        "concurrency": concurrency,
        "requests": len(workload),
        "completed": len(workload) - len(pending),
        "oom": False, "oom_reason": None,
        "decode_steps": sample.steps,
        "elapsed_s": elapsed,
        "output_tok_s": generated / max(elapsed, 1e-9),
        "output_tokens": generated,
        "peak_active_requests": sample.active_peak,
        "mean_active_requests": sample.active_sum / n,
        "fully_resident": sample.active_peak == min(concurrency, len(workload)),
        "used_kv_mb_mean": mb(sample.used_sum / n * bytes_per_token),
        "used_kv_mb_peak": mb(sample.used_peak * bytes_per_token),
        "allocated_kv_mb_mean": mb(sample.alloc_sum / n * bytes_per_token),
        "allocated_kv_mb_peak": mb(sample.alloc_peak * bytes_per_token),
        "kv_waste_pct_mean": 100.0 * (sample.alloc_sum - sample.used_sum) / max(sample.alloc_sum, 1),
        "kv_waste_pct_peak": 100.0 * (sample.alloc_peak - sample.used_peak) / max(sample.alloc_peak, 1),
        "peak_vram_mb": mb(peak_vram_bytes(device)),
    }


def run_mode(model, name: str, args, workload: list[Request], vocab: int) -> dict:
    grid = [c for c in args.concurrency]
    points, stop_reason = [], "grid_complete"
    for concurrency in grid:
        # Fresh engine per point: every point starts from an empty, identically sized pool.
        engine = make_engine(model, max_seqs=max(args.concurrency), max_len=args.input_max + args.max_tokens,
                             eos_id=[-1], block_size=args.block_size,
                             kv_tokens=args.kv_tokens or None, **engine_kwargs(name))
        pool_tokens = engine.runner.cache.num_blocks * engine.runner.cache.block_size
        limit_reason = None
        try:
            point = run_point(engine, concurrency, workload, args.max_tokens)
            print(f"[memory:{name}] concurrency={concurrency}: {point['output_tok_s']:.0f} tok/s, "
                  f"waste {point['kv_waste_pct_mean']:.1f}%, peak active {point['peak_active_requests']}, "
                  f"peak VRAM {point['peak_vram_mb']} MB", flush=True)
            if not point["fully_resident"] and concurrency <= len(workload):
                # Fewer than `concurrency` requests were ever active together although more were
                # waiting: the pool could not hold them (admission is limited by the cache alone).
                # The mode does not raise here, its requests just wait, so this is the same limit
                # an OOM marks for the others and the grid stops at it. (A concurrency above the
                # number of requests in the workload cannot show this: all of them fit or not.)
                limit_reason = "kv_pool_exhausted"
        except MemoryError as e:
            point = {"concurrency": concurrency, "oom": True, "oom_reason": f"kv_cache_oom: {e}"}
            limit_reason = "kv_cache_oom"
            print(f"[memory:{name}] concurrency={concurrency}: KV cache OOM ({e})", flush=True)
        except torch.cuda.OutOfMemoryError as e:
            point = {"concurrency": concurrency, "oom": True, "oom_reason": f"torch_cuda_oom: {e}"}
            limit_reason = "torch_cuda_oom"
            print(f"[memory:{name}] concurrency={concurrency}: CUDA OOM ({e})", flush=True)
        point["pool_tokens"] = pool_tokens
        point["pool_mb"] = mb(pool_tokens * engine.runner.cache.bytes_per_token)
        points.append(point)
        free_engine(engine)
        if limit_reason:
            stop_reason = f"{limit_reason}_at_{concurrency}"
            break
    ok = [p for p in points if not p["oom"]]
    resident = [p["concurrency"] for p in ok if p["fully_resident"]]
    return {
        "config": name, "label": CONFIG_LABELS[name], **engine_kwargs(name),
        "kv_pool_tokens": args.kv_tokens or "max_seqs*max_len",
        "points": points, "stop_reason": stop_reason,
        # Why and where the grid stopped: the first concurrency whose requests did not all fit
        # (kv_pool_exhausted | kv_cache_oom | torch_cuda_oom); None when the whole grid was served.
        "limit_reason": limit_reason, "limit_concurrency": points[-1]["concurrency"] if limit_reason else None,
        "max_resident_requests": max((p["peak_active_requests"] for p in ok), default=0),
        "max_fully_resident_concurrency": max(resident) if resident else 0,
        "peak_output_tok_s": max((p["output_tok_s"] for p in ok), default=None),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", default="bfloat16", help="bfloat16 | float16 | float32 | auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--modes", default="cb_contiguous,cb_paged,static_contiguous")
    parser.add_argument("--concurrency", default="4,8,16,32,48,64,96,128")
    parser.add_argument("--requests-per-point", type=int, default=64)
    parser.add_argument("--input-min", type=int, default=256)
    parser.add_argument("--input-max", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--real-min", type=int, default=64, help="shortest emulated generation")
    parser.add_argument("--real-max", type=int, default=1024, help="longest emulated generation")
    parser.add_argument("--kv-tokens", type=int, default=None,
                        help="KV pool budget in tokens, identical for every mode (default: max_seqs*max_len)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(out_root() / "raw"))
    args = parser.parse_args(argv)
    args.concurrency = [int(c) for c in args.concurrency.split(",") if c.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    rng = set_seed(args.seed)
    device_dtype = resolve_dtype(args.dtype)
    model, tokenizer, config = load_engine_model(args.model, args.dtype, args.device)
    vocab = config.vocab_size
    workload = build_workload(rng, args.requests_per_point, (args.input_min, args.input_max),
                              (args.real_min, args.real_max), vocab, args.max_tokens)
    result = {
        "model": args.model, "dtype": str(device_dtype), "device": str(next(model.parameters()).device),
        "block_size": args.block_size, "seed": args.seed, "date": utc_now(),
        "bytes_per_token": 2 * config.num_hidden_layers * config.num_key_value_heads
        * (getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
        * torch.empty((), dtype=device_dtype).element_size(),
        "workload": {"requests_per_point": args.requests_per_point, "input_len": [args.input_min, args.input_max],
                     "max_tokens": args.max_tokens, "real_len": [args.real_min, args.real_max],
                     "prompt_tokens": sum(len(r.prompt_ids) for r in workload),
                     "mean_real_len": sum(r.target_len for r in workload) / len(workload),
                     "loop": "closed", "concurrency_grid": args.concurrency},
        "kv_tokens_requested": args.kv_tokens, "modes": {},
    }
    for name in modes:
        result["modes"][name] = run_mode(model, name, args, workload, vocab)
        save_json(Path(args.out) / "memory_stress.json", result)      # partial results survive a crash
    save_json(Path(args.out) / "memory_stress.json", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
