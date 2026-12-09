# lightllm

A from-scratch LLM inference engine for the **Qwen3** architecture written in pure PyTorch. Built to implement and benchmark the core systems techniques behind modern LLM serving—**Continuous Batching**, **Paged KV-Cache**, **Chunked Prefill**, and **Preemption**—and to measure the exact gap against production engines like vLLM.

## Features

- **Pure PyTorch Qwen3 implementation:** Grouped-Query Attention (GQA), QK-RMSNorm, RoPE, SwiGLU, and `F.scaled_dot_product_attention` with `enable_gqa`, supporting both standard batched passes and ragged flat-stream mixed passes.
- **Paged KV-Cache:** Fixed-size physical block pool (`block_size=16`) with per-sequence logical-to-physical block tables, plus a contiguous KV baseline over the same physical pool for apples-to-apples ablation.
- **Continuous Batching & Chunked Prefill:** Iteration-level scheduling with a decode-first token budget (`chunk_size=512`), interleaving decode tokens and prompt chunks in a single forward pass, alongside a static batching baseline.
- **KV-Cache Preemption:** Evicts the newest running sequences under KV pool pressure and replays them from the front of the waiting queue instead of crashing with OOM.
- **OpenAI-Compatible Serving API:** FastAPI + Uvicorn server supporting `/v1/completions`, `/v1/chat/completions` (with SSE streaming), `/v1/models`, `/health`, and `/debug/memory`.
- **Reproducible Benchmark Suite:** End-to-end pipeline covering numerical correctness vs. HuggingFace `transformers`, open-loop serving sweeps via `vllm bench serve`, closed-loop KV-cache memory stress tests, and `torch.profiler` step breakdowns.

## Architecture Overview

```text
HTTP Request (FastAPI / Uvicorn)
        │
        ▼
┌───────────────────┐     ┌──────────────────────────────────┐
│     Scheduler     │◄───►│   CacheManager / BlockAllocator  │
│ (Continuous /     │     │ (Paged vs. Contiguous KV Pool)   │
│  Static + Chunks) │     └──────────────────────────────────┘
└─────────┬─────────┘
          │ Batch (decode tokens + prompt chunks, slot_mapping, block_tables)
          ▼
┌───────────────────┐     ┌──────────────────────────────────┐
│    ModelRunner    │────►│   Qwen3 Transformer (PyTorch)    │
│ (Pack, Run,       │     │ - Shared GEMMs (QKV, O, MLP)     │
│  LM-head filter)  │     │ - Gathered SDPA over Paged KV    │
└─────────┬─────────┘     └──────────────────────────────────┘
          │
          ▼
       Sampler  ──► SSE Token Stream
```

**How a mixed (chunked prefill) step executes:**
1. The scheduler reserves 1 token per active decode sequence and fills the remaining `chunk_size` token budget with slices of waiting/in-progress prompts.
2. All active tokens are packed into a single ragged tensor `[1, N, hidden_dim]` with explicit RoPE `positions` and KV `slot_mapping`.
3. Linear projections (`q/k/v_proj`, `o_proj`, SwiGLU MLP) run as unified GEMMs across all `N` tokens, letting memory-bound decode tokens piggyback on compute-bound prefill chunks.
4. Attention writes new K/V into physical cache slots, gathers history via `block_tables`, and computes causal SDPA separately for decode rows and prompt chunks.
5. Intermediate prompt chunks are dropped before `lm_head`; logits are computed only for decode tokens and the final token of completed prompts (`logits_rows`).

## Quickstart

### Installation

```bash
pip install -r requirements.txt
```

### Launch the API Server

```bash
python scripts/serve.py \
  --model-id Qwen/Qwen3-8B \
  --dtype bfloat16 \
  --batching-mode continuous \
  --kv-cache-mode paged \
  --chunk-size 512 \
  --max-model-len 2048 \
  --max-seqs 128 \
  --port 8000
```

Query with any OpenAI-compatible client or `curl`:

```bash
curl [http://127.0.0.1:8000/v1/completions](http://127.0.0.1:8000/v1/completions) \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-8B", "prompt": "PagedAttention works by", "max_tokens": 64, "stream": true}'
```

### Run Benchmarks & Tests

```bash
# Unit and integration tests
pytest

# Full benchmark suite (correctness, serving sweep vs vLLM, memory stress, profiler, report)
scripts/run_all_benchmarks.sh

# Smoke test on a smaller model
scripts/run_all_benchmarks.sh --quick --model Qwen/Qwen3-0.6B --dtype float32 --max-kv-tokens 8192
```

## Benchmarks

### Test Environment

- **GPU:** NVIDIA GeForce RTX 4090 (24 GB)
- **CPU:** AMD EPYC 75F3 (32 cores)
- **Stack:** PyTorch 2.14.0+cu130, CUDA 13.0, Transformers 5.25.1, vLLM 0.35.0 (reference)
- **Model & Budget:** `Qwen/Qwen3-8B` (`bfloat16`), `block_size=16`, `max_model_len=2048`, `max_seqs=128`, KV pool = `36,864` tokens (~5.06 GiB)

### 1. Serving Performance (`vllm bench serve`)

Open-loop Poisson arrivals (`burstiness=1.0`), 150 requests per rate, random input/output lengths (mean 256, `range_ratio=0.8`, `--ignore-eos`), streaming `/v1/completions`. SLO: **TTFT ≤ 500 ms**, **TPOT ≤ 100 ms** (Max Goodput RPS requires ≥ 90% of requests meeting both SLOs). Latencies below are reported at 1 RPS; throughput at peak tested load.

| System | p50 TTFT (ms) | p99 TTFT (ms) | p50 TPOT (ms) | p99 TPOT (ms) | p99 ITL (ms) | Peak Output (tok/s) | Max Goodput RPS | % of vLLM (tput / goodput) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static + Contiguous KV | 11477.3 | 25034.6 | 46.5 | 225.9 | 95.1 | 224 | < 1 | 14% / n/a |
| Continuous + Contiguous KV | 92.1 | 131.7 | 44.0 | 85.6 | 91.7 | 517 | 2 | 32% / 50% |
| **Continuous + Paged KV** | **91.8** | **159.4** | **44.7** | **72.1** | **84.8** | **558** | **2** | **35% / 50%** |
| vLLM (reference) | 72.1 | 97.9 | 18.5 | 19.6 | 39.9 | 1601 | 4 | reference |

![Latency vs Throughput](out/plots/01_latency_vs_throughput.png)

### 2. KV-Cache Ablation & Memory Stress

Closed-loop stress test with a fixed **36,864-token KV pool**, 64 requests per concurrency level, input 256–512 tokens, `max_tokens=1024` (actual output 64–1024 tokens).

| Configuration | Max Active Requests | Max Fully Resident Concurrency | Avg KV-Cache Waste | Peak Output (tok/s) |
|---|---:|---:|---:|---:|
| Static + Contiguous KV | 26 | 16 | 46.7–47.7% | 232 |
| Continuous + Contiguous KV | 26 | 16 | 48.2% | 358 |
| **Continuous + Paged KV** | **48** | **48** | **1.0%** | **476** |

Paged KV-cache eliminates ~47% internal fragmentation from worst-case `max_tokens` reservation, tripling the maximum fully resident concurrency (16 → 48) and raising closed-loop throughput by **2.05×** over Static+Contiguous and **1.33×** over Continuous+Contiguous.

![KV Cache Utilization](out/plots/03_kv_cache_utilization.png)

### 3. Decode Step Profiling (`torch.profiler`)

Measured on `cb_paged` at `seq_len=512` (10 warmup + 20 timed decode steps):

| Batch Size | Wall Step Time | Linear / MLP (GPU) | Attention (GPU) | Norm / RoPE / Sampling (GPU) | GPU Busy Total | Scheduler & Block Table (CPU) | PyTorch Eager Dispatch / GPU Idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| BS = 1 | 45.31 ms | 16.70 ms (37%) | 1.89 ms (4%) | 2.42 ms (5%) | 21.27 ms (47%) | 0.22 ms (0.5%) | ~23.82 ms (52.5%) |
| BS = 16 | 57.06 ms | 19.42 ms (34%) | 6.93 ms (12%) | 3.31 ms (6%) | 29.96 ms (52.5%) | 0.93 ms (1.6%) | ~26.16 ms (45.9%) |

![Step Execution Breakdown](out/plots/04_step_breakdown.png)

### 4. Correctness Check

Verified against HuggingFace `transformers` (`Qwen/Qwen3-8B`, `bfloat16`, SDPA) on 30 prompts (greedy decoding, 128 tokens):
- **First-token agreement:** 93.3%
- **Mean abs logit diff (step 0):** `4.25e-2` (standard `bfloat16` GEMM/reduction accumulation drift)
- **Mean matching prefix:** 68.4 / 128 tokens (36.7% exact full-sequence match)

## Why It Is Slower Than vLLM

Profiling reveals that **GPU compute time at BS=1 (21.3 ms) is already close to vLLM's end-to-end TPOT (18.5 ms)**. The 2.4× latency gap and 2.9× peak throughput gap come from four deliberate pure-PyTorch trade-offs:

1. **PyTorch Eager Dispatch Overhead (~24–26 ms/step, ~50% GPU idle):** Across 36 layers, Qwen3 executes ~2,000+ individual PyTorch ops per decode step (including 4 unfused manual `RMSNorm` calls and RoPE ops per layer). On an RTX 4090, small kernels finish faster than Python can enqueue them, leaving the GPU idle half the step. vLLM eliminates this via **CUDA Graphs**.
2. **Materialized `cache.gather()` instead of Fused PagedAttention:** Because PyTorch SDPA requires dense contiguous K/V tensors, `PagedKVCache.gather()` copies `[B, max_blocks, block_size, H, D]` out of physical blocks on every layer. At BS=16, `attn_gather` alone takes **2.74 ms** (nearly 40% of total attention time) and scales poorly at high concurrency—explaining why `cb_paged` TPOT degrades faster than `cb_contiguous` at 2–4 RPS when it admits more concurrent requests. vLLM reads physical blocks directly inside a fused Triton/FlashAttention kernel with zero intermediate copies.
3. **Unfused Linear & Elementwise Kernels:** Separate `q_proj/k_proj/v_proj`, `gate_proj/up_proj`, manual `RMSNorm`, and RoPE incur extra HBM reads/writes and kernel launches compared to fused QKV/MLP projections and Triton kernels.
4. **Python-Side Metadata & Short-Prompt Regime:** Per-step block table assembly (`0.86 ms` at BS=16 due to row-wise tensor copies) adds minor host overhead. Additionally, the default serving sweep uses 52–460 token prompts with `chunk_size=512`, so chunked prefill rarely splits individual prompts under that specific workload; its ITL benefit is most pronounced on long-context (1k–4k+) mixed workloads.

## Potential Next Steps

- **Quick pure-PyTorch wins:** Replace manual `RMSNorm` with `F.rms_norm`, fuse QKV and Gate/Up weight matrices, and vectorize `CacheManager.block_tables()` into a single H2D transfer.
- **CUDA Graphs / `torch.compile`:** Capture fixed-bucket decode graphs to recover the ~24 ms/step GPU idle time and bring BS=1 TPOT down toward ~20 ms.
- **Fused PagedAttention Kernel (Triton / FlashInfer):** Attend directly over `block_tables` without materializing dense K/V tensors via `cache.gather()`.
- **Automatic Prefix Caching:** Share immutable KV blocks across requests with identical system prompts via block hashing.
- **Quantization & Parallelism:** Add INT8/FP8 weight quantization and Tensor Parallelism for multi-GPU serving.
