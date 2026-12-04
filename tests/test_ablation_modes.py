"""Ablation modes: static / continuous batching x contiguous / paged KV cache.

The three engine configurations must produce the same greedy tokens; static
batching must not start a new batch before its longest request finishes; the
contiguous cache must reserve each request's maximum length up front.

Run:
    pytest tests/test_ablation_modes.py -v
"""

import pytest
from fastapi.testclient import TestClient

from core.api import create_app
from core.block_allocator import ContiguousBlockAllocator
from core.cache import PagedKVCache
from core.cache_manager import ContiguousCacheManager
from core.engine import make_engine
from core.model import Transformer
from core.scheduler import Scheduler
from core.sequence import SamplingParams, SeqStatus, Sequence
from tests.test_device import tiny_config

MODES = [("static", "contiguous"), ("continuous", "contiguous"), ("continuous", "paged")]
STATS_KEYS = {
    "kv_cache_mode", "batching_mode", "active_requests", "waiting_requests", "used_tokens",
    "allocated_tokens_capacity", "used_kv_bytes", "allocated_kv_bytes", "kv_waste_ratio",
    "peak_vram_bytes", "current_vram_bytes", "preemptions",
}

PROMPTS = [
    "Hello",
    "The capital of France is",
    "Once upon a time, in a distant land, there lived a little dragon who dreamed of flying",
    "def quicksort(arr):",
    "import os",
]
MAX_TOKENS = 32
MAX_SEQS = 3  # fewer slots than prompts, so requests really queue in every mode


def build(model, batching_mode, kv_cache_mode, **kwargs):
    return make_engine(model, batching_mode=batching_mode, kv_cache_mode=kv_cache_mode, **kwargs)


def run_to_end(engine):
    while engine.has_unfinished():
        engine.step()


# --- 1. output equivalence -------------------------------------------------
def test_all_modes_produce_identical_tokens(env):
    config, tokenizer, model, device = env
    prompt_ids = [tokenizer(p).input_ids for p in PROMPTS]
    max_len = max(len(ids) for ids in prompt_ids) + MAX_TOKENS + 1

    outputs = {}
    for mode in MODES:
        engine = build(model, *mode, max_seqs=MAX_SEQS, max_len=max_len, eos_id=tokenizer.eos_token_id)
        seqs = [engine.add_request(ids, max_tokens=MAX_TOKENS, temperature=0.0) for ids in prompt_ids]
        run_to_end(engine)
        outputs[mode] = [s.output_ids for s in seqs]
        assert engine.get_memory_stats()["active_requests"] == 0
        assert all(s.finish_reason in ("stop", "length") for s in seqs)

    reference = outputs[("continuous", "paged")]
    assert any(reference), "the reference run generated nothing"
    for mode, tokens in outputs.items():
        assert tokens == reference, f"{mode} output differs from continuous+paged"


# --- 2. static batching barrier ----------------------------------------------
def test_static_batch_waits_for_its_longest_request():
    model = Transformer(tiny_config())
    engine = build(model, "static", "contiguous", max_seqs=4, max_len=64, eos_id=-1)
    sched, cm = engine.scheduler, engine.runner.cm

    short = engine.add_request([1, 5, 7], max_tokens=10)
    long = engine.add_request([3, 9, 4, 2], max_tokens=40)
    engine.step()                                                   # prefill of the first batch
    assert [s.seq_id for s in sched.running] == [short.seq_id, long.seq_id]

    while short.status is not SeqStatus.FINISHED:
        engine.step()
    assert long.status is SeqStatus.RUNNING
    assert len(short.output_ids) == 10
    assert short.seq_id in cm.seq_block_tables, "finished row released its KV slots before the batch ended"

    # a request arriving while the batch runs must wait for the longest request
    late = engine.add_request([8, 2], max_tokens=5)
    while long.status is SeqStatus.RUNNING:
        batch = engine.step()
        assert short in batch.seqs, "static batch dropped a finished row instead of padding it"
        assert late.status is SeqStatus.WAITING and late.output_ids == []
        assert len(short.output_ids) == 10
    assert len(long.output_ids) == 40
    assert late.seq_id not in cm.seq_block_tables

    engine.step()                                                   # the next batch: prefill of `late`
    assert late.status is SeqStatus.RUNNING and len(late.output_ids) == 1
    run_to_end(engine)
    assert len(late.output_ids) == 5
    assert not cm.seq_block_tables and not sched.running


def test_static_batch_holds_finished_rows_in_memory():
    model = Transformer(tiny_config())
    engine = build(model, "static", "contiguous", max_seqs=4, max_len=64, eos_id=-1)
    short = engine.add_request([1, 5, 7], max_tokens=10)          # reserved_len 13
    long = engine.add_request([3, 9, 4, 2], max_tokens=40)        # reserved_len 44
    while short.status is not SeqStatus.FINISHED:
        engine.step()
    stats = engine.get_memory_stats()
    assert stats["allocated_tokens_capacity"] == 13 + 44
    # the cache holds prompt + generated - 1 tokens per running request
    assert stats["used_tokens"] == (3 + 9) + (4 + len(long.output_ids) - 1)
    assert stats["active_requests"] == 2
    run_to_end(engine)
    assert engine.get_memory_stats()["allocated_tokens_capacity"] == 0


# --- 3. contiguous vs paged memory accounting --------------------------------
def test_contiguous_block_allocator_keeps_runs_contiguous():
    alloc = ContiguousBlockAllocator(15)                            # exactly 3 x (1 + 4) blocks
    singles, runs = [], []
    for _ in range(3):                                              # single blocks alternating with runs
        singles.append(alloc.allocate(1))
        runs.append(alloc.allocate(4))
    assert singles == [0, 5, 10] and runs == [1, 6, 11]
    assert alloc.free_runs == [] and alloc.num_free == 0 and not alloc.can_allocate(1)
    with pytest.raises(MemoryError):
        alloc.allocate(1)

    for start in singles:
        alloc.free(start, 1)                                        # holes between the live runs
    assert alloc.num_free == 3
    assert alloc.can_allocate(1) and not alloc.can_allocate(2)
    alloc.free(runs[0], 4)                                          # 1..4 joins the hole at 0
    assert alloc.free_runs == [[0, 6], [10, 1]] and alloc.num_free == 7
    assert alloc.can_allocate(6) and not alloc.can_allocate(7)
    alloc.free(runs[1], 4)
    alloc.free(runs[2], 4)
    assert alloc.free_runs == [[0, 15]] and alloc.can_allocate(15)


@pytest.mark.parametrize("kv_cache_mode", ["contiguous", "paged"])
def test_reserved_memory_contiguous_vs_paged(env, kv_cache_mode):
    config, tokenizer, model, device = env
    max_tokens, actual_len, block_size = 512, 64, 16
    prompt_ids = tokenizer("Hello").input_ids
    engine = build(model, "continuous", kv_cache_mode, max_seqs=2, max_len=1024, eos_id=-1)

    seq = engine.add_request(prompt_ids, max_tokens=max_tokens, temperature=0.0)
    while seq.num_tokens < actual_len:
        engine.step()
    stats = engine.get_memory_stats()
    bytes_per_token = engine.runner.cache.bytes_per_token

    assert stats["kv_cache_mode"] == kv_cache_mode
    assert stats["used_tokens"] == actual_len - 1        # the last generated token is never cached
    assert stats["used_kv_bytes"] == (actual_len - 1) * bytes_per_token
    assert stats["allocated_kv_bytes"] == stats["allocated_tokens_capacity"] * bytes_per_token
    assert seq.num_tokens == actual_len and seq.status is SeqStatus.RUNNING

    if kv_cache_mode == "contiguous":
        # the whole maximum length is reserved although only `actual_len` tokens exist
        reserved = len(prompt_ids) + max_tokens
        assert stats["allocated_tokens_capacity"] == reserved
        assert stats["kv_waste_ratio"] == pytest.approx(1 - (actual_len - 1) / reserved)
        assert 0.70 <= stats["kv_waste_ratio"] <= 0.90
    else:
        assert stats["allocated_tokens_capacity"] == block_size * 4   # 64 tokens round to 4 blocks
        assert stats["kv_waste_ratio"] < block_size / actual_len


def test_fragmented_free_blocks_block_contiguous_admission():
    """Free blocks scattered between live requests only stop the contiguous cache."""
    model = Transformer(tiny_config())
    # pool: 3 slots x ceil(64 / 16) = 12 blocks. A long request reserves 4 blocks, a short one 1.
    for kv_cache_mode in ("contiguous", "paged"):
        engine = build(model, "continuous", kv_cache_mode, max_seqs=3, max_len=64, eos_id=-1)
        cm = engine.runner.cm
        first = engine.add_request([1] * 10, max_tokens=100)          # blocks 0-3
        short = engine.add_request([2, 3], max_tokens=5)              # block 4
        second = engine.add_request([3] * 10, max_tokens=100)         # blocks 5-8
        late = engine.add_request([4] * 10, max_tokens=100)          # 4 blocks, queued behind max_seqs
        while short.status is not SeqStatus.FINISHED:
            engine.step()
        assert late.status is SeqStatus.WAITING
        engine.step()                                                 # the scheduler re-tries `late`
        if kv_cache_mode == "contiguous":
            # 4 free blocks (the short request's block + a 3-block tail), but no run of 4
            assert cm.num_free_blocks == 4 and late.status is SeqStatus.WAITING
        else:                                                          # paged: blocks are taken one by one
            assert cm.num_free_blocks == 9 and late.status is SeqStatus.RUNNING
        run_to_end(engine)
        assert [len(s.output_ids) for s in (first, short, second, late)] == [54, 5, 54, 54]
        assert not cm.seq_block_tables


def test_request_that_cannot_fit_is_rejected():
    cache = PagedKVCache(num_layers=1, num_blocks=2, block_size=16, num_kv_heads=1, head_dim=4)
    cm = ContiguousCacheManager(cache, max_model_len=64)
    sched = Scheduler(cm, eos_id=-1, max_context=64)
    too_big = Sequence(0, [1, 2, 3], sampling=SamplingParams(max_tokens=100))   # 64 tokens -> 4 blocks
    with pytest.raises(MemoryError):
        sched.add(too_big)
    small = Sequence(1, [1, 2], sampling=SamplingParams(max_tokens=5))          # 7 tokens -> 1 block
    sched.add(small)
    assert sched.schedule().seqs == [small]
    assert cm.seq_reserved == {1: 7} and cm.allocated_tokens_capacity() == 7
    cm.append_tokens(1, 14)                                                       # fills the reserved block
    with pytest.raises(MemoryError):
        cm.append_tokens(1, 1)
    cm.free(small.seq_id)
    assert cm.num_free_blocks == 2 and cm.allocated_tokens_capacity() == 0


# --- 4. API ---------------------------------------------------------------
def test_debug_memory_endpoint(env):
    config, tokenizer, model, device = env
    app = create_app(model, tokenizer, max_seqs=2, max_len=256,
                     batching_mode="static", kv_cache_mode="contiguous")
    with TestClient(app) as client:
        body = client.get("/debug/memory")
        assert body.status_code == 200
        stats = body.json()
        assert set(stats) == STATS_KEYS
        assert stats["kv_cache_mode"] == "contiguous" and stats["batching_mode"] == "static"
        assert stats["active_requests"] == stats["waiting_requests"] == 0
        assert stats["used_tokens"] == stats["allocated_tokens_capacity"] == 0
        assert stats["kv_waste_ratio"] == 0.0
        assert stats["preemptions"] == 0
        if device.type == "cuda":
            assert stats["peak_vram_bytes"] >= stats["current_vram_bytes"] > 0
        elif device.type == "mps":                                   # torch reports no peak here
            assert stats["peak_vram_bytes"] is None and stats["current_vram_bytes"] > 0
        else:
            assert stats["peak_vram_bytes"] is None and stats["current_vram_bytes"] is None

        r = client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 5, "temperature": 0.0})
        assert r.status_code == 200
        stats = client.get("/debug/memory").json()
        assert stats["active_requests"] == stats["allocated_tokens_capacity"] == 0
