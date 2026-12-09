#!/usr/bin/env python3
"""Aggregate the raw results in <out>/raw into out/metrics.json, out/summary.md and four plots.

Every section is built from the files that exist; a missing benchmark is reported
as "no data" in its place instead of failing the whole report.

Usage: python benchmarks/generate_report.py --out out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import CONFIG_LABELS, out_root, save_json, utc_now

MB = 10 ** 6
SLO = {"ttft_ms": 500, "tpot_ms": 100}
GOODPUT_TARGET = 0.9          # "max goodput RPS" = highest rate with >= 90 % of requests inside both SLOs
STAGES = ["static_contiguous", "cb_contiguous", "cb_paged"]
LIMIT_LABELS = {   # why a mode's concurrency grid stopped (bench_memory.py: limit_reason)
    "kv_pool_exhausted": "KV pool exhausted, requests kept waiting",
    "kv_cache_oom": "KV cache OOM",
    "torch_cuda_oom": "CUDA OOM, out of VRAM"}
SYSTEMS = [*STAGES, "vllm"]
SHORT = {"static_contiguous": "Static+Contig", "cb_contiguous": "CB+Contig",
         "cb_paged": "CB+Paged", "vllm": "vLLM"}
COLORS = {"vllm": "#000000", "cb_paged": "#0072B2", "cb_contiguous": "#D55E00",
          "static_contiguous": "#009E73"}
MARKERS = {"vllm": "o", "cb_paged": "s", "cb_contiguous": "^", "static_contiguous": "D"}
STYLES = {"vllm": "-", "cb_paged": "-", "cb_contiguous": "--", "static_contiguous": ":"}
CAT_COLORS = {"attention": "#0072B2", "gemm": "#E69F00", "sampling_norm": "#009E73",
              "scheduler": "#8C8C8C", "cpu_dispatch": "#DDDDDD"}
OVERHEAD = {          # key -> (label, text colour on the plot)
    "scheduler": ("Scheduler & Block Table", "white"),
    "cpu_dispatch": ("PyTorch Eager / CPU Dispatch (GPU idle)", "black")}


# ----------------------------------------------------------------------------- loading
def load_json(path: Path):
    import json
    return json.loads(path.read_text())


def fmt(value, digits=1, suffix=""):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def nice(value):
    """Readable cell value: None -> n/a, torch.bfloat16 -> bfloat16."""
    if value is None:
        return "n/a"
    return str(value).replace("torch.", "")


def table(headers: list[str], rows: list[list]) -> str:
    line = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    return line + "".join("| " + " | ".join(nice(c) for c in row) + " |\n" for row in rows)


def serving_summary(points: list[dict]) -> dict:
    """Key numbers of one system over its request-rate sweep (raw vllm bench result dicts)."""
    points = sorted(points, key=lambda p: p["request_rate"])
    if not points:
        return {}
    pick = lambda p, k: p.get(k)
    at_one = min(points, key=lambda p: abs(p["request_rate"] - 1))
    peak = max(points, key=lambda p: p.get("output_throughput") or 0)
    good = [(p["request_rate"], p.get("goodput ttft_tpot")) for p in points]
    passing = [r for r, g in good if g is not None and g >= GOODPUT_TARGET]
    goodput_req_s = max(((r * g) for r, g in good if g is not None), default=None)
    return {
        "rates_tested": [p["request_rate"] for p in points],
        "at_1_rps": {"request_rate": at_one["request_rate"],
                     "p50_ttft_ms": pick(at_one, "p50_ttft_ms"), "p99_ttft_ms": pick(at_one, "p99_ttft_ms"),
                     "p50_tpot_ms": pick(at_one, "p50_tpot_ms"), "p99_tpot_ms": pick(at_one, "p99_tpot_ms"),
                     "p99_itl_ms": pick(at_one, "p99_itl_ms"),
                     "output_throughput": pick(at_one, "output_throughput")},
        "peak_output_tok_s": peak.get("output_throughput"),
        "peak_output_rps": peak["request_rate"],
        "max_goodput_rps": max(passing) if passing else None,
        "max_goodput_req_s": goodput_req_s,
        "goodput_by_rate": [{"request_rate": r, "goodput_ttft_tpot": g} for r, g in good],
    }


def load_all(out: Path) -> dict:
    raw = out / "raw"
    data = {"out": str(out), "env": None, "correctness": None, "serving": {}, "memory": None,
            "profiler": None}
    for name, path in (("env", raw / "env.json"), ("correctness", raw / "correctness.json"),
                       ("memory", raw / "memory_stress.json"),
                       ("profiler", raw / "profiler_breakdown.json")):
        if path.exists():
            data[name] = load_json(path)
    if data["profiler"]:
        split_overhead(data["profiler"])
    for cfg in SYSTEMS:
        folder = raw / "serving" / cfg
        points = [load_json(p) for p in sorted(folder.glob("rps_*.json"))] if folder.is_dir() else []
        if points:
            data["serving"][cfg] = {"points": sorted(points, key=lambda p: p["request_rate"]),
                                    "summary": serving_summary(points),
                                    "stop_reason": (load_json(folder / "sweep.json").get("stop_reason")
                                                    if (folder / "sweep.json").exists() else None)}
    return data


def split_overhead(prof: dict) -> None:
    """Split the former single 'Scheduler & Block Table / CPU overhead' category into the
    scheduler spans and the rest (PyTorch eager / CPU dispatch)."""
    for run in prof["runs"].values():
        cats = run["categories"]
        old = cats.get("scheduler_cpu_overhead")
        if old is None or "cpu_dispatch" in cats:
            continue
        spans = run.get("scheduler_spans_cpu_ms") or {}
        idle = old["ms_per_step"]
        scheduler = min(sum(spans.values()), idle)
        dispatch = idle - scheduler
        share = old["share_pct"]
        cats["scheduler"] = {"label": OVERHEAD["scheduler"][0], "ms_per_step": scheduler,
                             "share_pct": share * scheduler / idle if idle else 0.0}
        cats["cpu_dispatch"] = {"label": OVERHEAD["cpu_dispatch"][0], "ms_per_step": dispatch,
                                "share_pct": share - cats["scheduler"]["share_pct"]}
        del cats["scheduler_cpu_overhead"]
    for name in ("categories", "scheduler_category"):
        prof.pop(name, None)
    prof["scheduler_category"] = OVERHEAD["scheduler"][0]
    prof["dispatch_category"] = OVERHEAD["cpu_dispatch"][0]


# ----------------------------------------------------------------------------- metrics.json
def build_metrics(data: dict) -> dict:
    env = data["env"] or {}
    serving = {cfg: {"summary": s["summary"], "stop_reason": s["stop_reason"],
                     "points": [{k: p.get(k) for k in (
                         "request_rate", "p50_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p99_tpot_ms",
                         "p99_itl_ms", "output_throughput", "request_throughput", "goodput ttft",
                         "goodput tpot", "goodput ttft_tpot", "completed", "duration", "backend",
                         "burstiness", "num_prompts", "total_input_tokens", "total_output_tokens")}
                                 for p in s["points"]]}
                for cfg, s in data["serving"].items()}
    ref = serving.get("vllm", {}).get("summary", {})
    for cfg, entry in serving.items():
        s = entry["summary"]
        rel = {}
        if ref:
            rel = {
                "peak_output_tok_s_vs_vllm_pct": (100 * s["peak_output_tok_s"] / ref["peak_output_tok_s"]
                                                   if s.get("peak_output_tok_s") and ref.get("peak_output_tok_s") else None),
                "max_goodput_rps_vs_vllm_pct": (100 * s["max_goodput_rps"] / ref["max_goodput_rps"]
                                                if s.get("max_goodput_rps") and ref.get("max_goodput_rps") else None),
                "p99_ttft_at_1rps_vs_vllm_ratio": (s["at_1_rps"]["p99_ttft_ms"] / ref["at_1_rps"]["p99_ttft_ms"]
                                                   if s["at_1_rps"].get("p99_ttft_ms") and ref["at_1_rps"].get("p99_ttft_ms") else None),
            }
        entry["vs_vllm"] = rel

    mem = data["memory"]
    ablation = None
    if mem:
        ablation = {name: {k: v for k, v in m.items() if k != "points"}
                    for name, m in mem["modes"].items()}
    corr = data["correctness"]
    prof = data["profiler"]
    return {
        "generated_at": utc_now(),
        "environment": env,
        "slo": SLO, "goodput_target": GOODPUT_TARGET,
        "serving": serving,
        "ablation": ablation,
        "memory_stress": mem,
        "correctness": ({k: v for k, v in corr.items() if k not in ("rows",)} if corr else None),
        "step_breakdown": prof,
    }


# ----------------------------------------------------------------------------- summary.md
def env_table(env: dict) -> str:
    if not env:
        return "_No environment metadata (out/raw/env.json missing)._\n"
    gpu = env.get("gpu", {})
    rows = [
        ("Date", env.get("date", "n/a")),
        ("GPU", f"{gpu.get('name', 'n/a')} ({gpu.get('vram_mb', 'n/a')} MB)" if gpu.get("available") else "no NVIDIA GPU"),
        ("Driver / CUDA", f"{gpu.get('driver', 'n/a')} / {env.get('cuda', 'n/a')}"),
        ("CPU", f"{env.get('cpu', 'n/a')} ({env.get('cpu_count', 'n/a')} threads)"),
        ("PyTorch / CUDA", f"{env.get('torch', 'n/a')} / {env.get('cuda', 'n/a')}"),
        ("vLLM / Transformers", f"{env.get('vllm', 'n/a')} / {env.get('transformers', 'n/a')}"),
        ("Python", env.get("python", "n/a")),
        ("Model / dtype", f"{env.get('model', 'n/a')} ({env.get('dtype', 'n/a')})"),
        ("block_size / seed", f"{env.get('block_size', 'n/a')} / {env.get('seed', 'n/a')}"),
        ("max_model_len / max_seqs", f"{env.get('max_model_len', 'n/a')} / {env.get('max_seqs', 'n/a')}"),
        ("KV pool budget", f"{env.get('max_kv_tokens') or 'max_seqs x max_model_len'} tokens"),
        ("Git commit", f"`{env.get('git_commit', 'n/a')}`{' (dirty)' if env.get('git_dirty') else ''}"),
    ]
    return table(["Parameter", "Value"], [list(r) for r in rows])


def serving_tables(data: dict) -> str:
    serving = data["serving"]
    if not serving:
        return "_No serving data (out/raw/serving/)._\n"
    ref = serving.get("vllm", {}).get("summary")
    rows = []
    for cfg in SYSTEMS:
        if cfg not in serving:
            continue
        s = serving[cfg]["summary"]
        a, peak = s["at_1_rps"], s["peak_output_tok_s"]
        rel = ""
        if ref and cfg != "vllm" and peak and ref.get("peak_output_tok_s"):
            rel = f"{100 * peak / ref['peak_output_tok_s']:.0f}% / "
            rel += (f"{100 * s['max_goodput_rps'] / ref['max_goodput_rps']:.0f}%"
                    if s.get("max_goodput_rps") and ref.get("max_goodput_rps") else "n/a")
        rows.append([CONFIG_LABELS[cfg], fmt(a["p50_ttft_ms"]), fmt(a["p99_ttft_ms"]),
                     fmt(a["p50_tpot_ms"]), fmt(a["p99_tpot_ms"]), fmt(a["p99_itl_ms"]),
                     fmt(peak, 0), f"{s['peak_output_rps']:g}",
                     f"{s['max_goodput_rps']:g}" if s.get("max_goodput_rps") else f"< {s['rates_tested'][0]:g}",
                     rel or "reference"])
    first = serving[next(iter(serving))]["points"][0]
    text = (f"**Serving benchmark** - Open-loop Poisson arrivals (burstiness {nice(first.get('burstiness'))}), "
            f"{first.get('num_prompts', 'n/a')} requests per rate, streaming `/v1/completions` "
            f"(backend `{nice(first.get('backend'))}`); random dataset with a spread of lengths and "
            "`--ignore-eos`. Latencies at 1 request/s; throughput and goodput at the highest load "
            "tested. SLO: TTFT 500 ms, TPOT 100 ms; *Max Goodput RPS* is the highest request rate with "
            "\u2265 90 % of requests inside both SLOs; *% vLLM* compares peak output throughput / max "
            "goodput RPS with the reference.\n\n")
    text += table(["System", "p50 TTFT (ms)", "p99 TTFT (ms)", "p50 TPOT (ms)", "p99 TPOT (ms)",
                   "p99 ITL (ms)", "Peak output (tok/s)", "RPS at peak", "Max Goodput RPS", "% of vLLM"],
                  rows)
    # latency per rate
    rows = []
    for cfg in SYSTEMS:
        if cfg not in serving:
            continue
        for p in serving[cfg]["points"]:
            rows.append([SHORT[cfg], f"{p['request_rate']:g}", fmt(p.get("p50_ttft_ms")), fmt(p.get("p99_ttft_ms")),
                        fmt(p.get("p99_tpot_ms")), fmt(p.get("output_throughput"), 0),
                        fmt(100 * p["goodput ttft_tpot"], 0, "%") if p.get("goodput ttft_tpot") is not None else "n/a"])
    text += ("\n\n**Latency / throughput by request rate** (per system; the sweep of a system stops once "
              "p99 TTFT exceeds 15 s or requests fail).\n\n")
    text += table(["System", "RPS", "p50 TTFT (ms)", "p99 TTFT (ms)", "p99 TPOT (ms)", "Output (tok/s)",
                   "Goodput (TTFT+TPOT)"], rows)
    return text + "\n"


def memory_tables(data: dict) -> str:
    mem = data["memory"]
    if not mem:
        return "_No memory stress data (out/raw/memory_stress.json)._\n"
    modes = mem["modes"]
    w = mem["workload"]
    rows = []
    for name in STAGES:
        if name not in modes:
            continue
        m = modes[name]
        resident = m["max_fully_resident_concurrency"]
        stopped = (f"{m['limit_concurrency']} ({LIMIT_LABELS[m['limit_reason']]})" if m["limit_reason"]
                   else "not stopped (whole grid served)")
        rows.append([CONFIG_LABELS[name], m["max_resident_requests"],
                     resident if resident else "< grid start", stopped,
                     fmt(m.get("peak_output_tok_s"), 0)])
    text = (f"**Ablation study** - one KV pool of {modes[next(iter(modes))]['points'][0].get('pool_tokens', 'n/a')} "
            f"tokens for every mode; closed loop, {w['requests_per_point']} requests per concurrency, "
            f"input {w['input_len'][0]}-{w['input_len'][1]} tokens, `max_tokens={w['max_tokens']}`, "
            f"actual generation {w['real_len'][0]}-{w['real_len'][1]} tokens. A mode's grid stops at the "
            f"first concurrency it could not serve in full; \"resident\" means every request of the "
            f"concurrency point was active at once.\n\n")
    text += table(["Configuration", "Max requests active at once", "Max fully resident concurrency",
                   "Grid stopped at (reason)", "Peak output (tok/s)"], rows)
    rows = []
    for name in ("cb_contiguous", "cb_paged", "static_contiguous"):
        if name not in modes:
            continue
        for p in modes[name]["points"]:
            if p.get("oom"):
                continue
            rows.append([SHORT[name], p["concurrency"], p["peak_active_requests"],
                         fmt(p.get("used_kv_mb_mean")), fmt(p.get("allocated_kv_mb_mean")),
                         fmt(p.get("kv_waste_pct_mean"), 1, "%"), fmt(p.get("peak_vram_mb"), 0),
                         fmt(p.get("output_tok_s"), 0)])
    text += ("\n\n**Memory stress** - time-averaged over the decode steps of each concurrency point "
             "(MB = 10^6 bytes; waste = allocated minus used KV-cache).\n\n")
    text += table(["Mode", "Concurrency", "Peak active", "Used KV (MB)", "Allocated KV (MB)",
                   "KV-cache waste", "Peak VRAM (MB)", "Output (tok/s)"], rows)
    return text + "\n"


def correctness_table(data: dict) -> str:
    c = data["correctness"]
    if not c:
        return "_No correctness data (out/raw/correctness.json)._\n"
    return (f"**Correctness check** - {c['num_prompts']} raw prompts (longer than 2 x block_size={c['block_size']}), "
            f"greedy decoding, max_tokens={c['max_tokens']}; reference: HuggingFace {c['reference']['framework']} "
            f"({c['reference']['dtype']}, {c['reference']['attn_implementation']}), engine {c['config']} in "
            f"{c['dtype']} on {c['device']}.\n\n"
            + table(["Metric", "Value"], [
                ["Exact match (identical token ids)", f"{c['exact_match_pct']:.1f}% ({c['exact_matches']}/{c['num_prompts']})"],
                ["Token-level match before first divergence", f"{c['mean_token_level_match_pct']:.2f}%"],
                ["Mean matching prefix", f"{c['mean_common_prefix_tokens']:.1f} tokens"],
                ["First-token agreement", f"{c['first_token_agreement_pct']:.1f}%"],
                ["Max abs logit diff (first step)", f"{c['max_abs_logit_diff']:.3e}"],
                ["Mean abs logit diff (first step)", f"{c['mean_abs_logit_diff']:.3e}"]])) + "\n"


def breakdown_table(data: dict) -> str:
    prof = data["profiler"]
    if not prof:
        return "_No profiler data (out/raw/profiler_breakdown.json)._\n"
    order = ["attention", "gemm", "sampling_norm", "scheduler", "cpu_dispatch"]
    rows = []
    for bs, run in prof["runs"].items():
        cats = run["categories"]
        cells = [f"BS={bs}", fmt(run["step_ms"], 2)]
        for key in order:
            c = cats.get(key)
            cells.append(f"{c['ms_per_step']:.2f} ({c['share_pct']:.2f}%)" if c else "n/a")
        cells.append(fmt(run.get("gpu_idle_pct"), 1, "%"))
        rows.append(cells)
    run0 = next(iter(prof["runs"].values()))
    basis = ("category times are GPU kernel times; the scheduler is the CPU time of the scheduler "
             "spans and the eager / dispatch share is the rest of the step with the GPU idle"
             if str(run0.get("time_basis", "")).startswith("cuda")
             else "no CUDA device: category times are CPU operator times seen by the profiler and the "
                  "remainder is unattributed host time (development fallback, not a GPU measurement)")
    return (f"**Decode step breakdown** - `cb_paged`, seq_len {run0['seq_len']}, {run0['warmup_steps']} "
            f"warm-up + {run0['measured_steps']} measured steps, `torch.profiler`; step time is wall time "
            f"without the profiler; {basis}.\n\n"
            + table(["Batch", "Step (ms)", "Attention", "Linear / MLP", "Sampling, Norm/RoPE & Sync",
                     *OVERHEAD["scheduler"][:1], *OVERHEAD["cpu_dispatch"][:1], "GPU idle"], rows)) + "\n"


def build_summary(data: dict) -> str:
    env = data["env"] or {}
    parts = [
        "# Benchmark summary\n",
        f"Generated {utc_now()} from `{data['out']}`. Model `{env.get('model', 'n/a')}`, "
        f"dtype `{env.get('dtype', 'n/a')}`, block_size {env.get('block_size', 'n/a')}, seed {env.get('seed', 'n/a')}.\n",
        "## Reproducibility / Environment\n", env_table(env),
        "## Serving benchmark\n", serving_tables(data),
        "## Ablation study and memory stress\n", memory_tables(data),
        "## Correctness check\n", correctness_table(data),
        "## Step execution breakdown\n", breakdown_table(data),
    ]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- plots
def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_latency_vs_throughput(serving: dict, path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not serving:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cfg in SYSTEMS:
        if cfg not in serving:
            continue
        pts = serving[cfg]["points"]
        x = [p["request_rate"] for p in pts]
        axes[0].plot(x, [p.get("p99_ttft_ms") for p in pts], color=COLORS[cfg], marker=MARKERS[cfg],
                     linestyle=STYLES[cfg], label=SHORT[cfg])
        axes[1].plot(x, [p.get("p99_tpot_ms") for p in pts], color=COLORS[cfg], marker=MARKERS[cfg],
                     linestyle=STYLES[cfg], label=SHORT[cfg])
    axes[0].axhline(SLO["ttft_ms"], color="grey", linestyle="--", linewidth=1.2, label="SLO 500 ms")
    axes[1].axhline(SLO["tpot_ms"], color="grey", linestyle="--", linewidth=1.2, label="SLO 100 ms")
    for ax, title in zip(axes, ("p99 TTFT", "p99 TPOT")):
        style_axes(ax, "Request rate (RPS)", f"{title} (ms)")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


def plot_ablation(serving: dict, mem, path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    stages = [s for s in STAGES if (s in serving or (mem and s in mem["modes"]))]
    if not stages:
        return False
    thr = [(serving[s]["summary"]["peak_output_tok_s"] if s in serving else None) for s in stages]
    resident, limits = [], []
    for s in stages:
        if mem and s in mem["modes"]:
            m = mem["modes"][s]
            resident.append(m["max_resident_requests"])
            limits.append((m["limit_reason"], m["limit_concurrency"]))
        else:
            resident.append(None)
            limits.append((None, None))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(stages))

    def resident_label(v, s):
        if v is None:
            return None
        reason, at = limits[stages.index(s)]
        short = {"kv_pool_exhausted": "pool exhausted", "kv_cache_oom": "KV cache OOM",
                 "torch_cuda_oom": "CUDA OOM"}
        return f"{v:.0f}\n({short[reason]} at {at})" if reason else f"{v:.0f}\n(whole grid served)"

    for ax, values, color, ylabel, title, label in (
            (axes[0], thr, "#0072B2", "Peak output throughput (tok/s)", "Peak output throughput", None),
            (axes[1], resident, "#D55E00", "Requests active at once", "Max requests active at once",
             resident_label)):
        shown = [v if v is not None else 0 for v in values]
        bars = ax.bar(x, shown, color=color, width=0.6)
        for bar, v, s in zip(bars, values, stages):
            text = label(v, s) if label else (f"{v:.0f}" if v is not None else None)
            if text is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text, ha="center", va="bottom",
                        fontsize=8)
        ax.set_xticks(x, [SHORT[s] for s in stages])
        style_axes(ax, "Engine stage", ylabel)
        ax.set_title(title)
        ax.margins(y=0.15)             # room for the labels above the bars
        if any(v is None for v in values):
            ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


def plot_kv_utilization(mem, path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not mem:
        return False
    modes = [m for m in ("cb_contiguous", "static_contiguous", "cb_paged") if m in mem["modes"]]
    fig, axes = plt.subplots(1, len(modes), figsize=(4.6 * len(modes), 4.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], modes):
        pts = [p for p in mem["modes"][name]["points"] if not p.get("oom")]
        if not pts:
            continue
        x = np.arange(len(pts))
        used = [p["used_kv_mb_mean"] for p in pts]
        waste = [p["allocated_kv_mb_mean"] - p["used_kv_mb_mean"] for p in pts]
        ax.bar(x, used, color="#0072B2", width=0.65, label="Used by tokens")
        ax.bar(x, waste, bottom=used, color="#D55E00", width=0.65, alpha=0.85,
               label="Reserved but unused (waste / fragmentation)")
        for i, p in enumerate(pts):
            if p["allocated_kv_mb_mean"]:
                ax.text(i, p["allocated_kv_mb_mean"], f"{p['kv_waste_pct_mean']:.0f}%", ha="center",
                        va="bottom", fontsize=8)
        ax.set_xticks(x, [str(p["concurrency"]) for p in pts])
        style_axes(ax, "Concurrency", "KV-cache memory (MB)" if ax is axes[0][0] else "")
        ax.set_title(SHORT[name])
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


def plot_breakdown(prof, path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not prof or not prof["runs"]:
        return False
    order = ["attention", "gemm", "sampling_norm", "scheduler", "cpu_dispatch"]
    labels = {"attention": "Attention (PagedAttention / SDPA)", "gemm": "Linear / MLP (GEMM)",
              "sampling_norm": "Sampling, LayerNorm/RoPE & Sync", **{k: v[0] for k, v in OVERHEAD.items()}}
    dark = {k: v[1] for k, v in OVERHEAD.items()}
    keys = sorted(prof["runs"], key=lambda k: int(k))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(len(keys))
    for i, bs in enumerate(keys):
        cats = prof["runs"][bs]["categories"]
        bottom = 0.0
        for key in order:
            c = cats.get(key)
            if not c:
                continue
            share = c["share_pct"]
            ax.bar(i, share, bottom=bottom, color=CAT_COLORS[key], width=0.55,
                   label=labels[key] if i == 0 else None, edgecolor="white", linewidth=0.8)
            if share >= 7:
                ax.text(i, bottom + share / 2, f"{c['ms_per_step']:.1f} ms\n{share:.0f}%",
                        ha="center", va="center", fontsize=8.5,
                        color=dark.get(key, "white"))
            bottom += share
        sched = cats.get("scheduler")
        note = f"step {prof['runs'][bs]['step_ms']:.1f} ms" + (
            f" · scheduler {sched['ms_per_step']:.2f} ms ({sched['share_pct']:.1f}%)" if sched else "")
        ax.text(i, 101.5, note, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs, [f"BS={bs} (seq_len={prof['runs'][bs]['seq_len']})" for bs in keys])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    style_axes(ax, "Decode step configuration", "Share of step time")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def apply_style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.size": 10.5, "axes.titlesize": 11.5,
        "axes.labelsize": 10.5, "legend.fontsize": 9, "figure.dpi": 120, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "lines.linewidth": 1.6, "lines.markersize": 5, "font.stretch": "normal",
    })


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(out_root()))
    args = parser.parse_args(argv)
    out = Path(args.out)
    data = load_all(out)
    metrics = build_metrics(data)
    save_json(out / "metrics.json", metrics)
    (out / "summary.md").write_text(build_summary(data))

    try:
        apply_style()
    except Exception as e:                                  # pragma: no cover
        print(f"[report] matplotlib unavailable, plots skipped: {e}", file=sys.stderr)
        return 0
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    done = {
        "01_latency_vs_throughput.png": plot_latency_vs_throughput(data["serving"], plots / "01_latency_vs_throughput.png"),
        "02_ablation_study.png": plot_ablation(data["serving"], data["memory"], plots / "02_ablation_study.png"),
        "03_kv_cache_utilization.png": plot_kv_utilization(data["memory"], plots / "03_kv_cache_utilization.png"),
        "04_step_breakdown.png": plot_breakdown(data["profiler"], plots / "04_step_breakdown.png"),
    }
    missing = [name for name, ok in done.items() if not ok]
    print(f"[report] {out / 'metrics.json'} and {out / 'summary.md'} written; "
          f"{len(done) - len(missing)}/{len(done)} plots in {plots}"
          + (f"; skipped (no data): {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
