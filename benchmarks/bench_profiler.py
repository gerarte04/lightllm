#!/usr/bin/env python3
"""Step execution breakdown of one decode step (cb_paged) with torch.profiler.

The engine's decode step is called directly (Engine.step: schedule -> model ->
update) after a warmup, for batch size 1 and 16 at seq_len=512. The engine
is annotated with disjoint `record_function` spans (core/profiling.py); this
script attributes the GPU time of the kernels inside each span to one of four
categories and measures how much of the step the GPU spends idle:

  1. Attention (PagedAttention / SDPA): cache write, K/V gather, SDPA;
  2. Linear / MLP (GEMM): QKV, output and MLP projections, LM head;
  3. Sampling, LayerNorm/RoPE & Sync: RMSNorms, QK-norm/RoPE, sampler, embedding;
  4. Scheduler & Block Table: CPU time of the scheduler spans (schedule, reserve,
     block table, update);
  5. PyTorch Eager / CPU Dispatch (GPU idle): the rest of the step wall time
     minus GPU busy time, i.e. Python and kernel-launch gaps between the GPU
     kernels of an eager step.

On a machine without CUDA the categories are reported from CPU operator time
instead and the idle share is left empty.

Usage (normally through scripts/run_all_benchmarks.sh):
    python benchmarks/bench_profiler.py --model Qwen/Qwen3-8B --dtype bfloat16
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: import `benchmarks` and `core`

import argparse
import sys
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import torch

from benchmarks.common import (load_engine_model, out_root, random_token_ids, resolve_dtype,
                               save_json, set_seed, sync, utc_now)
from core import profiling
from core.engine import make_engine

CATEGORIES = {
    "attention": {"label": "Attention (PagedAttention / SDPA)",
                   "spans": ["attn_cache_write", "attn_gather", "attn_sdpa"]},
    "gemm": {"label": "Linear / MLP (GEMM)",
             "spans": ["attn_qkv_proj", "attn_o_proj", "mlp", "lm_head"]},
    "sampling_norm": {"label": "Sampling, LayerNorm/RoPE & Sync",
                      "spans": ["norm_input", "norm_post", "norm_final", "attn_rope", "sampling", "embed"]},
}
CPU_ONLY_SPANS = ["schedule", "reserve", "block_table", "update"]
ALL_SPANS = CPU_ONLY_SPANS + [s for c in CATEGORIES.values() for s in c["spans"]]


def build_engine(model, batch_size: int, seq_len: int, steps: int, args):
    # The requests must outlive every measured step (warm-up + timed + profiled): once they
    # reach max_tokens, Engine.step schedules nothing and the measurement would divide one
    # real step by the full count.
    engine = make_engine(model, max_seqs=batch_size, max_len=seq_len + steps + 16, eos_id=[-1],
                         block_size=args.block_size, batching_mode="continuous", kv_cache_mode="paged",
                         kv_tokens=args.kv_tokens or None)
    rng = set_seed(args.seed)
    vocab = model.config.vocab_size
    seqs = [engine.add_request(random_token_ids(rng, seq_len, vocab), max_tokens=steps + 2,
                               temperature=0.0, ignore_eos=True) for _ in range(batch_size)]
    while not all(seq.output_ids for seq in seqs):  # chunked prefill: the next steps decode at seq_len
        engine.step()
    return engine


def measured_step(engine) -> "Batch":
    """One decode step that must have run; an empty step means the batch ended early."""
    batch = engine.step()
    if batch is None or not batch.seqs:
        raise RuntimeError("no request was scheduled during a measured step: "
                           "the batch reached max_tokens before the measurement ended")
    return batch


def timed_steps(engine, n: int, device) -> float:
    sync(device)
    started = time.perf_counter()
    for _ in range(n):
        measured_step(engine)
    sync(device)
    return (time.perf_counter() - started) / n * 1000.0          # ms per step


def profile_steps(engine, n: int, device) -> dict:
    from torch.profiler import ProfilerActivity, profile
    from torch.autograd import DeviceType

    use_cuda = torch.device(device).type == "cuda"
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if use_cuda else [])
    with profile(activities=activities, record_shapes=False, with_stack=False) as prof:
        for _ in range(n):
            measured_step(engine)

    label_set = set(ALL_SPANS)
    gpu_busy = 0.0                       # microseconds
    kernel_time = defaultdict(float)
    cpu_span_time = defaultdict(float)  # CPU annotation events (also used on CUDA for device time)
    cpu_span_device = defaultdict(float)
    gpu_span_time = defaultdict(float)  # gpu_user_annotation events
    aten_cpu = defaultdict(float)
    annotations, children = [], []
    first_start, last_end = None, None
    for ev in prof.events():
        name = ev.name
        dev_type = getattr(ev, "device_type", None)
        rng = getattr(ev, "time_range", None)
        if rng is not None:
            first_start = rng.start if first_start is None else min(first_start, rng.start)
            last_end = rng.end if last_end is None else max(last_end, rng.end)
        if use_cuda and dev_type == DeviceType.CUDA:
            dur = float(getattr(ev, "self_device_time_total", 0) or getattr(ev, "device_time_total", 0) or 0)
            if name in label_set:
                gpu_span_time[name] += dur
            else:
                gpu_busy += dur
                kernel_time[name] += dur
            continue
        if name in label_set:
            annotations.append(ev)
            cpu_span_time[name] += float(getattr(ev, "cpu_time_total", 0) or 0)
            cpu_span_device[name] += float(getattr(ev, "device_time_total", 0) or 0)
        elif name.startswith("aten::"):
            children.append(ev)
            aten_cpu[name] += float(getattr(ev, "self_cpu_time_total", 0) or 0)

    # Operator -> innermost enclosing annotation (disjoint spans, so no double counting); the
    # self time of the operators is summed, which is the GPU kernel time launched inside a span
    # on CUDA and the operator time on CPU. A span's own device/cpu totals are kept as a cross-check.
    def attribute(field) -> dict:
        per = defaultdict(float)
        anns = sorted(annotations, key=lambda e: e.time_range.start)
        starts = [a.time_range.start for a in anns]
        for ev in children:
            rng = ev.time_range
            if rng is None:
                continue
            i = bisect_right(starts, rng.start) - 1
            for j in range(i, max(-1, i - 8), -1):
                if rng.end <= anns[j].time_range.end:
                    per[anns[j].name] += float(getattr(ev, field, 0) or 0)
                    break
        return per

    field = "self_device_time_total" if use_cuda else "self_cpu_time_total"
    span_time = attribute(field)
    basis = "cuda_kernel_time" if use_cuda else "cpu_operator_time"
    attributed = sum(span_time.values())
    if use_cuda and attributed <= 0:                 # fall back to the profiler's own attribution
        span_time = cpu_span_device if sum(cpu_span_device.values()) > 0 else gpu_span_time
        basis = "cuda_annotation_span"
    per_step = lambda d: sum(d.values()) / n / 1000.0                 # us -> ms per step
    categories = {}
    for key, cat in CATEGORIES.items():
        categories[key] = {"label": cat["label"], "ms_per_step": per_step({s: span_time.get(s, 0.0) for s in cat["spans"]})}
    cpu_overhead_ms = per_step({s: cpu_span_time.get(s, 0.0) for s in CPU_ONLY_SPANS})
    return {
        "time_basis": basis,
        "profiled_step_ms": (last_end - first_start) / n / 1000.0 if first_start is not None else None,
        "gpu_busy_ms_per_step": gpu_busy / n / 1000.0 if use_cuda else None,
        "gpu_time_attributed_ms_per_step": attributed / n / 1000.0 if use_cuda else None,
        "categories": categories,
        "scheduler_cpu_ms_per_step": cpu_overhead_ms,
        "scheduler_spans_cpu_ms": {s: cpu_span_time.get(s, 0.0) / n / 1000.0 for s in CPU_ONLY_SPANS},
        "top_kernels": sorted(
            ({"name": k[:80], "ms_per_step": v / n / 1000.0} for k, v in kernel_time.items()),
            key=lambda x: -x["ms_per_step"])[:12] if use_cuda else [],
        "top_aten_ops_cpu_ms": sorted(
            ({"name": k, "ms_per_step": v / n / 1000.0} for k, v in aten_cpu.items()),
            key=lambda x: -x["ms_per_step"])[:12],
        "sub_spans_ms_per_step": {s: span_time.get(s, 0.0) / n / 1000.0 for s in ALL_SPANS
                                  if s not in CPU_ONLY_SPANS},
    }


def profile_batch(model, batch_size: int, args) -> dict:
    # + prefill's token and a margin, so the requests also cover the profiled steps
    engine = build_engine(model, batch_size, args.seq_len, args.warmup + 2 * args.steps + 4, args)
    device = engine.runner.device
    for _ in range(args.warmup):
        engine.step()
    step_ms = timed_steps(engine, args.steps, device)
    profiled = profile_steps(engine, args.steps, device)

    cat_ms = {k: v["ms_per_step"] for k, v in profiled["categories"].items()}
    busy = profiled["gpu_busy_ms_per_step"]
    if busy is None:
        # CPU fallback: the remainder is everything the operator timing did not attribute
        # (scheduler, Python, BLAS threads outside the op events).
        total = max(profiled["profiled_step_ms"] or step_ms, 1e-9)
        idle_ms = max(total - sum(cat_ms.values()), 0.0)
    else:
        total = max(step_ms, 1e-9)
        idle_ms = max(step_ms - busy, 0.0)
    scheduler_ms = min(sum(profiled["scheduler_spans_cpu_ms"].values()), idle_ms)
    cat_ms["scheduler"] = scheduler_ms
    cat_ms["cpu_dispatch"] = idle_ms - scheduler_ms
    profiled["categories"]["scheduler"] = {"label": "Scheduler & Block Table", "ms_per_step": scheduler_ms}
    profiled["categories"]["cpu_dispatch"] = {
        "label": "PyTorch Eager / CPU Dispatch (GPU idle)", "ms_per_step": idle_ms - scheduler_ms}
    shares = {k: 100.0 * v / total for k, v in cat_ms.items()}
    for key in profiled["categories"]:
        profiled["categories"][key]["share_pct"] = shares[key]

    from benchmarks.common import free_engine
    cache = engine.runner.cache
    pool_mb = 2 * cache.k_cache.numel() * cache.k_cache.element_size() / 10 ** 6
    result = {
        "batch_size": batch_size, "seq_len": args.seq_len, "warmup_steps": args.warmup,
        "measured_steps": args.steps, "block_size": args.block_size,
        "config": "cb_paged", "kv_pool_mb": pool_mb,
        "step_ms": step_ms,                                   # wall time without the profiler
        "gpu_idle_pct": (100.0 * idle_ms / total) if busy is not None else None,
        **profiled,
    }
    free_engine(engine)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dtype", default="bfloat16", help="bfloat16 | float16 | float32 | auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--batch-sizes", default="1,16")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--kv-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(out_root() / "raw"))
    args = parser.parse_args(argv)
    args.batch_sizes = [int(b) for b in args.batch_sizes.split(",") if b.strip()]

    set_seed(args.seed)
    model, _, _ = load_engine_model(args.model, args.dtype, args.device)
    profiling.enable()
    result = {
        "model": args.model, "dtype": str(resolve_dtype(args.dtype)),
        "device": str(next(model.parameters()).device), "date": utc_now(),
        "categories": {k: v["label"] for k, v in CATEGORIES.items()},
        "scheduler_category": "Scheduler & Block Table",
        "dispatch_category": "PyTorch Eager / CPU Dispatch (GPU idle)",
        "runs": {},
    }
    for batch_size in args.batch_sizes:
        run = profile_batch(model, batch_size, args)
        result["runs"][str(batch_size)] = run
        print(f"[profile] batch={batch_size}: step {run['step_ms']:.2f} ms, "
              f"gpu busy {run['gpu_busy_ms_per_step']}, "
              + ", ".join(f"{k} {v['ms_per_step']:.2f}ms ({v['share_pct']:.0f}%)"
                          for k, v in run["categories"].items()), flush=True)
    profiling.enable(False)
    save_json(Path(args.out) / "profiler_breakdown.json", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
