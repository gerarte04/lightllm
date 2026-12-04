#!/usr/bin/env bash
# Reproducible benchmark pipeline of the lightllm engine.
#
# Stages (each one logs to out/logs/, results go to out/):
#   correctness  our engine (cb_paged) vs HuggingFace transformers          -> out/raw/correctness.json
#   serving     vllm bench serve sweep of every engine config + vLLM      -> out/raw/serving/<config>/
#   memory      closed-loop KV-cache stress test of every engine config    -> out/raw/memory_stress.json
#   profile     torch.profiler breakdown of one decode step (cb_paged)     -> out/raw/profiler_breakdown.json
#   report      out/metrics.json, out/summary.md, out/plots/*.png
#
# Usage:
#   scripts/run_all_benchmarks.sh                      # full run, Qwen/Qwen3-8B
#   scripts/run_all_benchmarks.sh --quick              # smoke test of the pipeline (small loads)
#   scripts/run_all_benchmarks.sh --only serving       # one stage: correctness|serving|memory|profile|report
#   scripts/run_all_benchmarks.sh --skip-vllm          # skip the reference vLLM server
#   scripts/run_all_benchmarks.sh --model Qwen/Qwen3-0.6B --dtype float32 --max-kv-tokens 8192
#
# PYTHON (default: python) selects the interpreter; it needs torch, transformers and matplotlib,
# plus vllm for the serving stage.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="Qwen/Qwen3-8B"
ONLY="all"
QUICK=0
SKIP_VLLM=0
OUT="$REPO_ROOT/out"
PYTHON="${PYTHON:-python}"
DTYPE="bfloat16"
DEVICE=""                     # empty = engine default (cuda -> mps -> cpu)
BLOCK_SIZE=16
SEED=0
MAX_SEQS=128
MAX_MODEL_LEN=2048
MAX_KV_TOKENS=36864           # ~5.1 GiB of KV for Qwen3-8B in bf16 (144 KB per token) on a 24 GB card
PORT=8000
RATES="1,2,4,8,12,16,24"
NUM_PROMPTS=150
NUM_WARMUPS=10
CONCURRENCY="4,8,16,32,48,64,96,128"
REQUESTS_PER_POINT=64
SERVER_TIMEOUT=1800           # seconds to wait for a server to load the model
VRAM_FREE_MB=1024             # wait until the GPU reports at most this much memory in use

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        --skip-vllm) SKIP_VLLM=1; shift ;;
        --model) MODEL="$2"; shift 2 ;;
        --quick) QUICK=1; shift ;;
        --out) OUT="$2"; shift 2 ;;
        --dtype) DTYPE="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --block-size) BLOCK_SIZE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --max-seqs) MAX_SEQS="$2"; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
        --max-kv-tokens) MAX_KV_TOKENS="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --rates) RATES="$2"; shift 2 ;;
        --num-prompts) NUM_PROMPTS="$2"; shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --requests-per-point) REQUESTS_PER_POINT="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ "$QUICK" == 1 ]]; then
    RATES="1,4"
    NUM_PROMPTS=16
    NUM_WARMUPS=2
    CONCURRENCY="2,4,8"
    REQUESTS_PER_POINT=6
fi

RAW="$OUT/raw"
LOGS="$OUT/logs"
RUN="$OUT/run"
PID_FILE="$RUN/servers.pid"
mkdir -p "$RAW" "$LOGS" "$RUN" "$OUT/plots"
: > "$PID_FILE"

log()  { echo "[$(date +%H:%M:%S)] $*"; }
warn() { echo "[$(date +%H:%M:%S)] WARNING: $*" >&2; }

# ---------------------------------------------------------------- server lifecycle
start_server() {
    # start_server <name> <command...>: background process, logs in out/logs/<name>.log.
    # The command replaces a subshell, so it is not a job of this shell (no "Terminated" noise).
    local name="$1"; shift
    log "starting server '$name': $*"
    ( exec "$@" ) > "$LOGS/$name.log" 2>&1 &
    local pid=$!
    disown "$pid" 2>/dev/null || true      # not a job of this shell: no "Terminated" notice on stop
    echo "$pid $name" >> "$PID_FILE"
    SERVER_PID="$pid"
}

server_alive() { kill -0 "$1" 2>/dev/null; }

http_ok() { curl -sf -m 10 "$BASE_URL/v1/models" > /dev/null 2>&1; }

wait_ready() {
    # wait_ready <name> <pid>: poll /v1/models until the server answers or the process dies
    local name="$1" pid="$2" waited=0
    until http_ok; do
        if ! server_alive "$pid"; then
            warn "server '$name' exited during startup; last log lines:"
            tail -n 25 "$LOGS/$name.log" >&2 || true
            return 1
        fi
        if (( waited >= SERVER_TIMEOUT )); then
            warn "server '$name' not ready after ${SERVER_TIMEOUT}s"
            return 1
        fi
        sleep 3; waited=$((waited + 3))
    done
    log "server '$name' ready after ${waited}s"
}

stop_server() {
    # stop_server <pid> <name>: SIGTERM, then SIGKILL, then wait for the VRAM to be released
    local pid="$1" name="${2:-server}"
    if server_alive "$pid"; then
        log "stopping server '$name' (pid $pid)"
        kill "$pid" 2>/dev/null || true
        pkill -P "$pid" 2>/dev/null || true
        local waited=0
        while server_alive "$pid" && (( waited < 30 )); do sleep 1; waited=$((waited + 1)); done
        if server_alive "$pid"; then
            warn "server '$name' ignored SIGTERM, sending SIGKILL"
            pkill -9 -P "$pid" 2>/dev/null || true
            kill -9 "$pid" 2>/dev/null || true
            sleep 2
        fi
        wait "$pid" 2>/dev/null || true       # reap a job of this shell without the "Terminated" notice
    fi
    sed -i.bak "/^$pid /d" "$PID_FILE" 2>/dev/null && rm -f "$PID_FILE.bak"
    wait_vram_free
}

wait_vram_free() {
    # The next server needs the whole card: wait until the GPU memory is released.
    command -v nvidia-smi > /dev/null 2>&1 || return 0
    local waited=0 used
    while (( waited < 120 )); do
        used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
        if [[ -n "$used" ]] && (( used <= VRAM_FREE_MB )); then
            log "GPU memory released (${used} MiB in use)"
            return 0
        fi
        sleep 3; waited=$((waited + 3))
    done
    warn "GPU still reports ${used:-?} MiB in use after ${waited}s; continuing"
}

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -s "$PID_FILE" ]]; then
        log "cleaning up servers"
        while read -r pid name; do stop_server "$pid" "$name" < /dev/null; done < "$PID_FILE"
    fi
    exit "$status"
}

BASE_URL="http://127.0.0.1:$PORT"

# ---------------------------------------------------------------- stages
# Every stage runs in a subshell with `set -e`, so it fails at its first error and
# returns a non-zero status while the main script carries on with the next stage.
stage_env() (
    set -e
    "$PYTHON" benchmarks/collect_env.py --model "$MODEL" --dtype "$DTYPE" --block-size "$BLOCK_SIZE" \
        --seed "$SEED" --max-kv-tokens "$MAX_KV_TOKENS" --max-model-len "$MAX_MODEL_LEN" \
        --max-seqs "$MAX_SEQS" --out "$RAW"
)

stage_correctness() (
    set -e
    local_args=()
    [[ -n "$DEVICE" ]] && local_args+=(--device "$DEVICE")
    if [[ "$QUICK" == 1 ]]; then
        "$PYTHON" benchmarks/bench_correctness.py --model "$MODEL" --dtype "$DTYPE" --block-size "$BLOCK_SIZE" \
            --seed "$SEED" --out "$RAW" --num-prompts 6 --max-tokens 48 ${local_args[@]+"${local_args[@]}"}
    else
        "$PYTHON" benchmarks/bench_correctness.py --model "$MODEL" --dtype "$DTYPE" --block-size "$BLOCK_SIZE" \
            --seed "$SEED" --out "$RAW" ${local_args[@]+"${local_args[@]}"}
    fi
)

run_serving_config() {
    # run_serving_config <config> <server command...>; sets SWEEP_FAILED on any failure
    local config="$1"; shift
    start_server "serving_$config" "$@"
    if wait_ready "serving_$config" "$SERVER_PID"; then
        if ! "$PYTHON" benchmarks/bench_serving.py --config "$config" --base-url "$BASE_URL" --model "$MODEL" \
                --out "$RAW/serving/$config" --rates "$RATES" --num-prompts "$NUM_PROMPTS" \
                --num-warmups "$NUM_WARMUPS" --seed "$SEED"; then
            warn "serving sweep '$config' failed"
            SWEEP_FAILED=1
        fi
    else
        warn "server for '$config' did not start; skipping its serving sweep"
        SWEEP_FAILED=1
    fi
    stop_server "$SERVER_PID" "serving_$config"
}

stage_serving() (
    set -e
    if ! command -v vllm > /dev/null 2>&1; then
        warn "\`vllm\` is not on PATH: the serving stage needs it both as the load generator (vllm bench serve) and as the reference; skipping"
        exit 1
    fi
    SWEEP_FAILED=0
    local_args=(--max-seqs "$MAX_SEQS" --max-model-len "$MAX_MODEL_LEN" --max-kv-tokens "$MAX_KV_TOKENS"
                --block-size "$BLOCK_SIZE" --dtype "$DTYPE" --port "$PORT")
    [[ -n "$DEVICE" ]] && local_args+=(--device "$DEVICE")
    for config in static_contiguous cb_contiguous cb_paged; do
        case "$config" in
            static_contiguous) modes=(--batching-mode static --kv-cache-mode contiguous) ;;
            cb_contiguous)    modes=(--batching-mode continuous --kv-cache-mode contiguous) ;;
            cb_paged)         modes=(--batching-mode continuous --kv-cache-mode paged) ;;
        esac
        run_serving_config "$config" "$PYTHON" scripts/serve.py --model-id "$MODEL" ${modes[@]+"${modes[@]}"} ${local_args[@]+"${local_args[@]}"}
    done
    if [[ "$SKIP_VLLM" == 0 ]]; then
        run_serving_config vllm vllm serve "$MODEL" --dtype "$DTYPE" --no-enable-prefix-caching \
            --gpu-memory-utilization 0.90 --max-model-len "$MAX_MODEL_LEN" --port "$PORT"
    else
        log "--skip-vllm: reference vLLM server skipped"
    fi
    if (( SWEEP_FAILED )); then exit 1; fi
)

stage_memory() (
    set -e
    local_args=()
    [[ -n "$DEVICE" ]] && local_args+=(--device "$DEVICE")
    if [[ "$QUICK" == 1 ]]; then
        local_args+=(--input-min 64 --input-max 96 --max-tokens 64 --real-min 8 --real-max 48)
    fi
    "$PYTHON" benchmarks/bench_memory.py --model "$MODEL" --dtype "$DTYPE" --block-size "$BLOCK_SIZE" \
        --concurrency "$CONCURRENCY" --requests-per-point "$REQUESTS_PER_POINT" --kv-tokens "$MAX_KV_TOKENS" \
        --seed "$SEED" --out "$RAW" ${local_args[@]+"${local_args[@]}"}
)

stage_profile() (
    set -e
    local_args=()
    [[ -n "$DEVICE" ]] && local_args+=(--device "$DEVICE")
    if [[ "$QUICK" == 1 ]]; then local_args+=(--batch-sizes 1,4 --seq-len 64 --warmup 2 --steps 4); fi
    "$PYTHON" benchmarks/bench_profiler.py --model "$MODEL" --dtype "$DTYPE" --block-size "$BLOCK_SIZE" \
        --seed "$SEED" --out "$RAW" ${local_args[@]+"${local_args[@]}"}
)

stage_report() (
    set -e
    "$PYTHON" benchmarks/generate_report.py --out "$OUT"
    log "report: $OUT/summary.md, $OUT/metrics.json, $OUT/plots"
)

trap cleanup EXIT INT TERM

log "model=$MODEL dtype=$DTYPE device=${DEVICE:-auto} out=$OUT quick=$QUICK only=$ONLY"
for dep in torch transformers; do
    "$PYTHON" -c "import $dep" 2> /dev/null || warn "python dependency '$dep' is missing in $PYTHON"
done
command -v vllm > /dev/null 2>&1 || warn "vllm is not installed: the serving stage will be skipped"
"$PYTHON" -c "import matplotlib" 2> /dev/null || warn "matplotlib is not installed: plots will be skipped"

FAILED=()
for stage in env correctness serving memory profile report; do
    if [[ "$ONLY" != "all" && "$ONLY" != "$stage" ]]; then continue; fi
    log "=== stage: $stage ==="
    set +e
    "stage_$stage"
    status=$?
    set -e
    if (( status != 0 )); then
        warn "stage '$stage' failed (exit $status); continuing with the remaining stages"
        FAILED+=("$stage")
    fi
done

log "done. failed stages: ${FAILED[*]:-none}"
if (( ${#FAILED[@]} )); then exit 1; fi
