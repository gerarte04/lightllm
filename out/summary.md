# Benchmark summary

Generated 2026-12-08T15:18:35Z from `/root/lightllm/out`. Model `Qwen/Qwen3-8B`, dtype `bfloat16`, block_size 16, seed 0.

## Reproducibility / Environment

| Parameter | Value |
|---|---|
| Date | 2026-12-08T12:32:29Z |
| GPU | NVIDIA GeForce RTX 4090 (24564 MB) |
| Driver / CUDA | 595.112.07 / 13.0 |
| CPU | AMD Ryzen 9 7950X 16-Core Processor (32 threads) |
| PyTorch / CUDA | 2.14.0+cu130 / 13.0 |
| vLLM / Transformers | 0.35.0 / 5.25.1 |
| Python | 3.12.3 |
| Model / dtype | Qwen/Qwen3-8B (bfloat16) |
| block_size / seed | 16 / 0 |
| max_model_len / max_seqs | 2048 / 128 |
| KV pool budget | 36864 tokens |
| Git commit | `fd71012b1530846544a9cc74f1ab42763ee5505e` |

## Serving benchmark

**Serving benchmark** - Open-loop Poisson arrivals (burstiness 1.0), 150 requests per rate, streaming `/v1/completions` (backend `openai`); random dataset with a spread of lengths and `--ignore-eos`. Latencies at 1 request/s; throughput and goodput at the highest load tested. SLO: TTFT 500 ms, TPOT 50 ms; *Max Goodput RPS* is the highest request rate with ≥ 90 % of requests inside both SLOs; *% vLLM* compares peak output throughput / max goodput RPS with the reference.

| System | p50 TTFT (ms) | p99 TTFT (ms) | p50 TPOT (ms) | p99 TPOT (ms) | p99 ITL (ms) | Peak output (tok/s) | RPS at peak | Max Goodput RPS | % of vLLM |
|---|---|---|---|---|---|---|---|---|---|
| Static Batching + Contiguous KV-cache | 8505.0 | 20147.3 | 35.4 | 167.3 | 72.4 | 238 | 1 | < 1 | 15% / n/a |
| Continuous Batching + Contiguous KV-cache | 63.2 | 114.7 | 32.7 | 124.3 | 92.3 | 593 | 8 | 1 | 37% / 25% |
| Continuous Batching + Paged KV-cache | 62.8 | 109.1 | 32.7 | 49.1 | 87.3 | 607 | 8 | 1 | 38% / 25% |
| vLLM (reference) | 65.2 | 94.9 | 18.4 | 19.4 | 38.3 | 1590 | 24 | 4 | reference |


**Latency / throughput by request rate** (per system; the sweep of a system stops once p99 TTFT exceeds 15 s or requests fail).

| System | RPS | p50 TTFT (ms) | p99 TTFT (ms) | p99 TPOT (ms) | Output (tok/s) | Goodput (TTFT+TPOT) |
|---|---|---|---|---|---|---|
| Static+Contig | 1 | 8505.0 | 20147.3 | 167.3 | 238 | 1% |
| CB+Contig | 1 | 63.2 | 114.7 | 124.3 | 243 | 97% |
| CB+Contig | 2 | 69.1 | 122.9 | 199.0 | 450 | 31% |
| CB+Contig | 4 | 163.1 | 14597.6 | 124.2 | 564 | 7% |
| CB+Contig | 8 | 8962.0 | 26992.7 | 489.2 | 593 | 1% |
| CB+Paged | 1 | 62.8 | 109.1 | 49.1 | 249 | 99% |
| CB+Paged | 2 | 73.5 | 138.5 | 109.7 | 452 | 31% |
| CB+Paged | 4 | 89.7 | 7259.1 | 585.0 | 584 | 7% |
| CB+Paged | 8 | 118.8 | 26348.7 | 552.3 | 607 | 1% |
| vLLM | 1 | 65.2 | 94.9 | 19.4 | 257 | 100% |
| vLLM | 2 | 67.7 | 111.8 | 21.0 | 493 | 100% |
| vLLM | 4 | 75.9 | 154.9 | 24.4 | 904 | 100% |
| vLLM | 8 | 145.1 | 2839.4 | 34.8 | 1441 | 61% |
| vLLM | 12 | 195.8 | 6615.8 | 37.4 | 1509 | 57% |
| vLLM | 16 | 267.9 | 8449.1 | 42.1 | 1548 | 55% |
| vLLM | 24 | 321.6 | 10663.5 | 51.2 | 1590 | 58% |


## Ablation study and memory stress

**Ablation study** - one KV pool of 36864 tokens for every mode; closed loop, 64 requests per concurrency, input 256-512 tokens, `max_tokens=1024`, actual generation 64-1024 tokens. A mode's grid stops at the first concurrency it could not serve in full; "resident" means every request of the concurrency point was active at once.

| Configuration | Max requests active at once | Max fully resident concurrency | Grid stopped at (reason) | Peak output (tok/s) |
|---|---|---|---|---|
| Static Batching + Contiguous KV-cache | 26 | 16 | 32 (KV pool exhausted, requests kept waiting) | 246 |
| Continuous Batching + Contiguous KV-cache | 26 | 16 | 32 (KV pool exhausted, requests kept waiting) | 384 |
| Continuous Batching + Paged KV-cache | 32 | 32 | 48 (CUDA OOM, out of VRAM) | 437 |


**Memory stress** - time-averaged over the decode steps of each concurrency point (MB = 10^6 bytes; waste = allocated minus used KV-cache).

| Mode | Concurrency | Peak active | Used KV (MB) | Allocated KV (MB) | KV-cache waste | Peak VRAM (MB) | Output (tok/s) |
|---|---|---|---|---|---|---|---|
| CB+Contig | 4 | 4 | 427.1 | 824.4 | 48.2% | 22036 | 142 |
| CB+Contig | 8 | 8 | 802.0 | 1547.8 | 48.2% | 22220 | 234 |
| CB+Contig | 16 | 16 | 1452.0 | 2803.3 | 48.2% | 22651 | 333 |
| CB+Contig | 32 | 26 | 1912.1 | 3691.5 | 48.2% | 23152 | 384 |
| CB+Paged | 4 | 4 | 427.1 | 431.5 | 1.0% | 22036 | 142 |
| CB+Paged | 8 | 8 | 802.0 | 810.1 | 1.0% | 22220 | 234 |
| CB+Paged | 16 | 16 | 1452.0 | 1466.8 | 1.0% | 22651 | 332 |
| CB+Paged | 32 | 32 | 2410.5 | 2434.9 | 1.0% | 23460 | 437 |
| Static+Contig | 4 | 4 | 437.7 | 837.6 | 47.7% | 22051 | 100 |
| Static+Contig | 8 | 8 | 885.1 | 1672.0 | 47.1% | 22253 | 151 |
| Static+Contig | 16 | 16 | 1775.2 | 3343.6 | 46.9% | 22655 | 223 |
| Static+Contig | 32 | 26 | 2406.3 | 4512.5 | 46.7% | 23152 | 246 |


## Correctness check

**Correctness check** - 30 raw prompts (longer than 2 x block_size=16), greedy decoding, max_tokens=128; reference: HuggingFace transformers==5.25.1 (torch.bfloat16, sdpa), engine cb_paged in torch.bfloat16 on cuda.

| Metric | Value |
|---|---|
| Exact match (identical token ids) | 33.3% (10/30) |
| Token-level match before first divergence | 58.31% |
| Mean matching prefix | 74.6 tokens |
| First-token agreement | 100.0% |
| Max abs logit diff (first step) | 5.000e-01 |
| Mean abs logit diff (first step) | 4.381e-02 |


## Step execution breakdown

**Decode step breakdown** - `cb_paged`, seq_len 512, 10 warm-up + 20 measured steps, `torch.profiler`; step time is wall time without the profiler; category times are GPU kernel times; the remainder of the step is GPU idle time.

| Batch | Step (ms) | Attention | Linear / MLP | Sampling, Norm/RoPE & Sync | Scheduler / CPU overhead | GPU idle |
|---|---|---|---|---|---|---|
| BS=1 | 22.96 | 1.78 (8%) | 16.64 (72%) | 2.28 (10%) | 2.01 (9%) | 8.7% |
| BS=16 | 32.47 | 7.60 (23%) | 19.37 (60%) | 3.28 (10%) | 1.92 (6%) | 5.9% |

