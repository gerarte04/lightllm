# Benchmark summary

Generated 2026-12-09T15:48:10Z from `out`. Model `Qwen/Qwen3-8B`, dtype `bfloat16`, block_size 16, seed 0.

## Reproducibility / Environment

| Parameter | Value |
|---|---|
| Date | 2026-12-09T14:06:06Z |
| GPU | NVIDIA GeForce RTX 4090 (24564 MB) |
| Driver / CUDA | 595.112.07 / 13.0 |
| CPU | AMD EPYC 75F3 32-Core Processor (128 threads) |
| PyTorch / CUDA | 2.14.0+cu130 / 13.0 |
| vLLM / Transformers | 0.35.0 / 5.25.1 |
| Python | 3.12.3 |
| Model / dtype | Qwen/Qwen3-8B (bfloat16) |
| block_size / seed | 16 / 0 |
| max_model_len / max_seqs | 2048 / 128 |
| KV pool budget | 36864 tokens |
| Git commit | `f6d1ee0a3ece9ec23b1403be9235d4ba653f56e1` (dirty) |

## Serving benchmark

**Serving benchmark** - Open-loop Poisson arrivals (burstiness 1.0), 150 requests per rate, streaming `/v1/completions` (backend `openai`); random dataset with a spread of lengths and `--ignore-eos`. Latencies at 1 request/s; throughput and goodput at the highest load tested. SLO: TTFT 500 ms, TPOT 100 ms; *Max Goodput RPS* is the highest request rate with ≥ 90 % of requests inside both SLOs; *% vLLM* compares peak output throughput / max goodput RPS with the reference.

| System | p50 TTFT (ms) | p99 TTFT (ms) | p50 TPOT (ms) | p99 TPOT (ms) | p99 ITL (ms) | Peak output (tok/s) | RPS at peak | Max Goodput RPS | % of vLLM |
|---|---|---|---|---|---|---|---|---|---|
| Static Batching + Contiguous KV-cache | 11477.3 | 25034.6 | 46.5 | 225.9 | 95.1 | 224 | 1 | < 1 | 14% / n/a |
| Continuous Batching + Contiguous KV-cache | 92.1 | 131.7 | 44.0 | 85.6 | 91.7 | 517 | 4 | 2 | 32% / 50% |
| Continuous Batching + Paged KV-cache | 91.8 | 159.4 | 44.7 | 72.1 | 84.8 | 558 | 8 | 2 | 35% / 50% |
| vLLM (reference) | 72.1 | 97.9 | 18.5 | 19.6 | 39.9 | 1601 | 24 | 4 | reference |


**Latency / throughput by request rate** (per system; the sweep of a system stops once p99 TTFT exceeds 15 s or requests fail).

| System | RPS | p50 TTFT (ms) | p99 TTFT (ms) | p99 TPOT (ms) | Output (tok/s) | Goodput (TTFT+TPOT) |
|---|---|---|---|---|---|---|
| Static+Contig | 1 | 11477.3 | 25034.6 | 225.9 | 224 | 1% |
| CB+Contig | 1 | 92.1 | 131.7 | 85.6 | 237 | 99% |
| CB+Contig | 2 | 119.5 | 223.3 | 81.9 | 433 | 100% |
| CB+Contig | 4 | 787.8 | 16728.2 | 132.9 | 517 | 47% |
| CB+Paged | 1 | 91.8 | 159.4 | 72.1 | 240 | 100% |
| CB+Paged | 2 | 126.9 | 227.1 | 235.0 | 417 | 95% |
| CB+Paged | 4 | 196.5 | 9822.7 | 254.2 | 525 | 21% |
| CB+Paged | 8 | 309.5 | 27894.0 | 724.4 | 558 | 9% |
| vLLM | 1 | 72.1 | 97.9 | 19.6 | 257 | 100% |
| vLLM | 2 | 75.6 | 117.7 | 21.3 | 492 | 100% |
| vLLM | 4 | 84.5 | 163.9 | 24.8 | 903 | 100% |
| vLLM | 8 | 114.4 | 1312.1 | 34.5 | 1471 | 86% |
| vLLM | 12 | 170.0 | 6111.4 | 41.1 | 1519 | 65% |
| vLLM | 16 | 214.5 | 8306.7 | 42.4 | 1564 | 65% |
| vLLM | 24 | 298.4 | 10605.4 | 64.5 | 1601 | 69% |


## Ablation study and memory stress

**Ablation study** - one KV pool of 36864 tokens for every mode; closed loop, 64 requests per concurrency, input 256-512 tokens, `max_tokens=1024`, actual generation 64-1024 tokens. A mode's grid stops at the first concurrency it could not serve in full; "resident" means every request of the concurrency point was active at once.

| Configuration | Max requests active at once | Max fully resident concurrency | Grid stopped at (reason) | Peak output (tok/s) |
|---|---|---|---|---|
| Static Batching + Contiguous KV-cache | 26 | 16 | 32 (KV pool exhausted, requests kept waiting) | 232 |
| Continuous Batching + Contiguous KV-cache | 26 | 16 | 32 (KV pool exhausted, requests kept waiting) | 358 |
| Continuous Batching + Paged KV-cache | 48 | 48 | 64 (KV cache OOM) | 476 |


**Memory stress** - time-averaged over the decode steps of each concurrency point (MB = 10^6 bytes; waste = allocated minus used KV-cache).

| Mode | Concurrency | Peak active | Used KV (MB) | Allocated KV (MB) | KV-cache waste | Peak VRAM (MB) | Output (tok/s) |
|---|---|---|---|---|---|---|---|
| CB+Contig | 4 | 4 | 427.1 | 824.4 | 48.2% | 21900 | 98 |
| CB+Contig | 8 | 8 | 800.3 | 1545.0 | 48.2% | 21927 | 183 |
| CB+Contig | 16 | 16 | 1441.7 | 2783.8 | 48.2% | 21990 | 305 |
| CB+Contig | 32 | 26 | 1892.1 | 3655.0 | 48.2% | 22053 | 358 |
| CB+Paged | 4 | 4 | 427.1 | 431.4 | 1.0% | 21900 | 99 |
| CB+Paged | 8 | 8 | 800.3 | 808.4 | 1.0% | 21927 | 184 |
| CB+Paged | 16 | 16 | 1441.7 | 1456.5 | 1.0% | 21990 | 301 |
| CB+Paged | 32 | 32 | 2373.4 | 2397.9 | 1.0% | 22109 | 412 |
| CB+Paged | 48 | 48 | 3008.2 | 3039.7 | 1.0% | 22217 | 476 |
| Static+Contig | 4 | 4 | 437.7 | 837.6 | 47.7% | 22051 | 70 |
| Static+Contig | 8 | 8 | 885.1 | 1672.0 | 47.1% | 22253 | 118 |
| Static+Contig | 16 | 16 | 1775.2 | 3343.6 | 46.9% | 22655 | 209 |
| Static+Contig | 32 | 26 | 2406.3 | 4512.5 | 46.7% | 23152 | 232 |


## Correctness check

**Correctness check** - 30 raw prompts (longer than 2 x block_size=16), greedy decoding, max_tokens=128; reference: HuggingFace transformers==5.25.1 (torch.bfloat16, sdpa), engine cb_paged in torch.bfloat16 on cuda.

| Metric | Value |
|---|---|
| Exact match (identical token ids) | 36.7% (11/30) |
| Token-level match before first divergence | 53.44% |
| Mean matching prefix | 68.4 tokens |
| First-token agreement | 93.3% |
| Max abs logit diff (first step) | 4.531e-01 |
| Mean abs logit diff (first step) | 4.248e-02 |


## Step execution breakdown

**Decode step breakdown** - `cb_paged`, seq_len 512, 10 warm-up + 20 measured steps, `torch.profiler`; step time is wall time without the profiler; category times are GPU kernel times; the scheduler is the CPU time of the scheduler spans and the eager / dispatch share is the rest of the step with the GPU idle.

| Batch | Step (ms) | Attention | Linear / MLP | Sampling, Norm/RoPE & Sync | Scheduler & Block Table | PyTorch Eager / CPU Dispatch (GPU idle) | GPU idle |
|---|---|---|---|---|---|---|---|
| BS=1 | 45.31 | 1.89 (4.18%) | 16.70 (36.85%) | 2.42 (5.35%) | 0.22 (0.50%) | 23.81 (52.55%) | 53.0% |
| BS=16 | 57.06 | 6.93 (12.15%) | 19.42 (34.03%) | 3.31 (5.81%) | 0.93 (1.62%) | 26.17 (45.86%) | 47.5% |

