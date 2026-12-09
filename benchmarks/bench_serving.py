#!/usr/bin/env python3
"""Serving benchmark sweep for ONE already running server, driven by `vllm bench serve`.

Open-loop Poisson arrivals (--burstiness 1.0), random dataset with a spread of
lengths, streaming completions. For every request rate in --rates the raw
result JSON is stored as <out>/rps_<rate>.json; the sweep stops for this
configuration when p99 TTFT exceeds --ttft-stop-ms, requests fail, the server
stops answering, or the tool times out (guard against overloading a server).

Usage (normally through scripts/run_all_benchmarks.sh):
    python benchmarks/bench_serving.py --config cb_paged --base-url http://127.0.0.1:8000 \
        --model Qwen/Qwen3-8B --out out/raw/serving/cb_paged
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: import `benchmarks` and `core`

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from benchmarks.common import CONFIGS, save_json, utc_now

REQUIRED_FLAGS = [                 # (flag, value) pairs; every flag must exist in the installed vLLM
    ("--percentile-metrics", "ttft,tpot,itl,e2el"),
    ("--metric-percentiles", "50,95,99"),
    ("--dataset", "random"),
    ("--random-input-len", "256"),
    ("--random-output-len", "256"),
    ("--random-range-ratio", "0.8"),
    ("--burstiness", "1.0"),
    ("--backend", "openai"),
    ("--endpoint", "/v1/completions"),
]
REQUIRED_SWITCHES = ["--save-result", "--save-detailed", "--ignore-eos"]
FLAG_ALIASES = {"--dataset": "--dataset-name"}   # renamed in newer vLLM releases (same meaning)
GOODPUT = ("--goodput", ["ttft:500", "tpot:100"])  # nargs="+": one "KEY:VALUE" per argument, no comma form
SLO = {"ttft_ms": 500, "tpot_ms": 100}
HELP_CACHE: dict[str, str] = {}


def vllm_bench_help() -> str:
    if "help" not in HELP_CACHE:
        proc = subprocess.run(["vllm", "bench", "serve", "--help"], capture_output=True, text=True)
        text = proc.stdout + proc.stderr
        if "--num-prompts" not in text:      # newer releases print only a group summary; the flags are in --help=all
            proc = subprocess.run(["vllm", "bench", "serve", "--help=all"], capture_output=True, text=True)
            text += proc.stdout + proc.stderr
        HELP_CACHE["help"] = text
    return HELP_CACHE["help"]


def supported_flags() -> set[str]:
    return set(re.findall(r"(--[a-z][a-z0-9-]*)", vllm_bench_help()))


def pick_backend() -> str:
    """`openai` in current vLLM releases; fall back to a renamed completions backend."""
    match = re.search(r"--backend\s*\{([^}]*)\}", vllm_bench_help())
    choices = {c.strip() for c in match.group(1).split(",")} if match else set()
    for candidate in ("openai", "openai-completions", "openai-completion"):
        if not choices or candidate in choices:
            return candidate
    return "openai"


def build_command(args, rate: float) -> list[str]:
    flags = supported_flags()
    missing = [f for f, _ in REQUIRED_FLAGS + [GOODPUT] if f not in flags and FLAG_ALIASES.get(f) not in flags]
    missing += [f for f in REQUIRED_SWITCHES if f not in flags]
    if missing:
        raise SystemExit(f"this vLLM release lacks required `vllm bench serve` flags: {missing}")
    cmd = ["vllm", "bench", "serve", "--model", args.model, "--tokenizer", args.tokenizer or args.model,
           "--request-rate", f"{rate:g}", "--num-prompts", str(args.num_prompts),
           "--seed", str(args.seed)]
    for flag, value in [*REQUIRED_FLAGS, GOODPUT]:
        cmd += [FLAG_ALIASES.get(flag, flag) if flag not in flags else flag]
        cmd += value if isinstance(value, list) else [value]
    cmd += REQUIRED_SWITCHES
    optional = {
        "--num-warmups": str(args.num_warmups),
        "--result-dir": str(Path(args.out).resolve()),
        "--result-filename": f"rps_{rate:g}.json",
        "--max-concurrency": str(args.max_concurrency) if args.max_concurrency else None,
    }
    for flag, value in optional.items():
        if value is not None and flag in flags:
            cmd += [flag, value]
    return cmd


def server_healthy(base_url: str, timeout: float = 10.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def extract_metrics(result: dict) -> dict:
    """Flat view of the numbers the report needs (keys differ slightly across vLLM versions)."""
    out = {}
    for key, value in result.items():
        if isinstance(value, (int, float)) and any(
                k in key for k in ("ttft", "tpot", "itl", "e2el", "throughput", "goodput", "completed",
                                   "num_prompts", "duration", "request_rate")):
            out[key] = value
    return out


def run_point(args, rate: float, log_path: Path) -> tuple[dict | None, str]:
    cmd = build_command(args, rate)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[serving:{args.config}] rate={rate:g} rps: {' '.join(cmd)}", flush=True)
    started = time.perf_counter()
    with open(log_path, "a") as log:
        log.write(f"\n===== {utc_now()} rate={rate:g} =====\n{' '.join(cmd)}\n")
        log.flush()
        try:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.point_timeout)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        return None, f"exit_code_{proc.returncode}"

    out_dir = Path(args.out)
    target = out_dir / f"rps_{rate:g}.json"
    if not target.exists():                       # older versions ignore --result-filename
        candidates = sorted(out_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        candidates = [p for p in candidates if "detailed" not in p.name and "servify" not in p.name]
        if not candidates:
            return None, "no_result_file"
        shutil.move(str(candidates[-1]), str(target))
    result = json.loads(target.read_text())
    if "goodput ttft_tpot" not in result and result.get("request_goodput") is not None:
        # newer vLLM reports request_goodput in req/s; the report needs the share of completed requests
        result["goodput ttft_tpot"] = (result["request_goodput"] / result["request_throughput"]
                                       if result.get("request_throughput") else None)
    result["bench_elapsed_s"] = elapsed
    save_json(target, result)
    return result, "ok"


def sweep(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not shutil.which("vllm"):
        print("[serving] `vllm` is not on PATH; install vllm to run the serving benchmark", file=sys.stderr)
        return 2
    log_path = out_dir / "vllm_bench.log"
    points, stop_reason = [], None

    for rate in args.rates:
        if not server_healthy(args.base_url):
            stop_reason = "server_unreachable"
            break
        result, status = run_point(args, rate, log_path)
        if result is None:
            stop_reason = f"{status}: vllm bench serve failed at {rate:g} rps"
            break
        m = extract_metrics(result)
        p99_ttft = m.get("p99_ttft_ms")
        completed = m.get("completed", m.get("num_completed"))
        point = {
            "request_rate_rps": rate, "file": f"rps_{rate:g}.json",
            "p50_ttft_ms": m.get("p50_ttft_ms", m.get("median_ttft_ms")),
            "p99_ttft_ms": p99_ttft,
            "p50_tpot_ms": m.get("p50_tpot_ms", m.get("median_tpot_ms")),
            "p99_tpot_ms": m.get("p99_tpot_ms"),
            "p99_itl_ms": m.get("p99_itl_ms"),
            "output_throughput_tok_s": m.get("output_throughput"),
            "request_throughput_req_s": m.get("request_throughput"),
            "goodput_ttft": m.get("goodput ttft"),
            "goodput_tpot": m.get("goodput tpot"),
            "goodput_ttft_tpot": m.get("goodput ttft_tpot"),
            "completed": completed, "duration_s": m.get("duration"),
        }
        points.append(point)
        print(f"[serving:{args.config}] {rate:g} rps: p99 ttft {p99_ttft} ms, "
              f"{point['output_throughput_tok_s']} tok/s, goodput {point['goodput_ttft_tpot']}", flush=True)
        if completed is not None and completed < args.num_prompts:
            stop_reason = "incomplete_requests"
            break
        if p99_ttft is not None and p99_ttft > args.ttft_stop_ms:
            stop_reason = "p99_ttft_exceeded"
            break
        time.sleep(args.pause)

    if stop_reason is None:
        stop_reason = "sweep_complete"
    if not server_healthy(args.base_url):
        stop_reason += "+server_unreachable_after_sweep"
    summary = {
        "config": args.config, "model": args.model, "base_url": args.base_url,
        "backend": pick_backend(), "endpoint": "/v1/completions",
        "workload": {"dataset": "random", "random_input_len": 256, "random_output_len": 256,
                     "random_range_ratio": 0.8, "ignore_eos": True, "burstiness": 1.0,
                     "num_prompts": args.num_prompts, "num_warmups": args.num_warmups,
                     "seed": args.seed, "max_concurrency": args.max_concurrency},
        "slo": SLO, "ttft_stop_ms": args.ttft_stop_ms,
        "rates_requested": args.rates, "stop_reason": stop_reason, "date": utc_now(),
        "points": points,
    }
    save_json(out_dir / "sweep.json", summary)
    print(f"[serving:{args.config}] {len(points)}/{len(args.rates)} points, stopped: {stop_reason}")
    return 0 if points else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, choices=[*CONFIGS, "vllm"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--tokenizer", default=None, help="defaults to --model")
    parser.add_argument("--out", required=True, help="raw output dir of this config, e.g. out/raw/serving/cb_paged")
    parser.add_argument("--rates", default="1,2,4,8,12,16,24", help="comma separated request rates (rps)")
    parser.add_argument("--num-prompts", type=int, default=150)
    parser.add_argument("--num-warmups", type=int, default=10)
    parser.add_argument("--max-concurrency", type=int, default=None, help="unset = open loop")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ttft-stop-ms", type=float, default=15000.0,
                        help="stop raising the rate once p99 TTFT exceeds this (ms)")
    parser.add_argument("--point-timeout", type=float, default=2400.0, help="seconds allowed per rate")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between rates (queues drain)")
    args = parser.parse_args(argv)
    args.rates = [float(r) for r in args.rates.split(",") if r.strip()]
    return args


if __name__ == "__main__":
    sys.exit(sweep(parse_args()))
