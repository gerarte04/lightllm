"""Preemption (continuous batching, paged KV cache): when a running sequence lacks the
block its next token needs, the newest running sequences are evicted, re-queued and
re-prefilled (prompt + output so far) instead of the engine raising MemoryError.

Without preemption the same load fails half-way: that is the path the API turns into
503 responses while its generation loop keeps running (see tests/test_api_recovery.py).

Run:
    pytest tests/test_preemption.py -v
"""

import pytest
import torch

from core.engine import make_engine
from core.model import Transformer
from core.sequence import SeqStatus
from tests.test_device import tiny_config

BLOCK_SIZE = 4
MAX_LEN = 64


def build(model, kv_tokens=None, preempt=False, max_seqs=4):
    return make_engine(model, max_seqs=max_seqs, max_len=MAX_LEN, eos_id=-1, pad_id=0,
                       block_size=BLOCK_SIZE, kv_tokens=kv_tokens, preempt=preempt)


def run_to_end(engine):
    while engine.has_unfinished():
        engine.step()


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Transformer(tiny_config()).eval()


def reference_outputs(model, prompts, max_tokens):
    """Greedy outputs of the same requests in a pool that never runs out of blocks."""
    engine = build(model)
    seqs = [engine.add_request(p, max_tokens=max_tokens, temperature=0.0) for p in prompts]
    run_to_end(engine)
    return [s.output_ids for s in seqs]


# --- 1. a load that overflows the pool --------------------------------------
OVERFLOW = ([[1, 5, 7, 2], [3, 9, 4, 6], [8, 2, 5, 1], [7, 4, 0, 3]], 20)   # 24 tokens -> 6 blocks each


def test_pool_overflow_raises_without_preemption(model):
    engine = build(model, kv_tokens=48, preempt=False)                    # 12 blocks < 4 x 6
    prompts, max_tokens = OVERFLOW
    seqs = [engine.add_request(p, max_tokens=max_tokens, temperature=0.0) for p in prompts]
    with pytest.raises(MemoryError):
        run_to_end(engine)
    # Recovery: the engine is reset and serves again with every block back in the pool.
    engine.reset()
    assert all(s.status is SeqStatus.FINISHED and s.finish_reason == "error" for s in seqs)
    assert not engine.has_unfinished()
    assert engine.runner.cm.num_free_blocks == engine.runner.cache.num_blocks
    seq = engine.add_request([1, 5, 7, 2], max_tokens=6, temperature=0.0)
    run_to_end(engine)
    assert len(seq.output_ids) == 6 and seq.finish_reason == "length"


def test_preemption_completes_a_load_that_overflows_the_pool(model):
    prompts, max_tokens = OVERFLOW
    refs = reference_outputs(model, prompts, max_tokens)

    engine = build(model, kv_tokens=48, preempt=True)
    seqs = [engine.add_request(p, max_tokens=max_tokens, temperature=0.0) for p in prompts]
    run_to_end(engine)

    assert engine.scheduler.preemptions > 0, "the pool was never exhausted"
    assert all(s.finish_reason == "length" and len(s.output_ids) == max_tokens for s in seqs)
    assert [s.output_ids for s in seqs] == refs, "preempted requests generated different tokens"
    assert engine.get_memory_stats()["preemptions"] == engine.scheduler.preemptions
    cm = engine.runner.cm
    assert not cm.seq_block_tables and not cm.seq_lengths                  # nothing leaks
    assert cm.num_free_blocks == engine.runner.cache.num_blocks


# --- 2. who is evicted -------------------------------------------------------
def test_newest_sequence_evicts_itself_when_it_is_the_one_short_of_a_block(model):
    """`A` still has room in its blocks while the newer `B` needs one and the pool is
    empty: B (not A) is preempted; B resumes once A has finished."""
    engine = build(model, kv_tokens=12, preempt=True)                     # 3 blocks
    cm = engine.runner.cm
    a = engine.add_request([1, 5, 7, 2], max_tokens=4, temperature=0.0)    # 8 tokens -> 2 blocks
    b = engine.add_request([3, 9], max_tokens=8, temperature=0.0)         # 10 tokens -> 3 blocks
    a_out, b_out = [], []
    while engine.has_unfinished() and engine.scheduler.preemptions == 0:
        engine.step()
        a_out, b_out = list(a.output_ids), list(b.output_ids)

    assert engine.scheduler.preemptions == 1, "B was never preempted"
    assert b.status is SeqStatus.WAITING and b.resumed
    assert b.seq_id not in cm.seq_block_tables, "the preempted request kept its blocks"
    assert engine.scheduler.waiting[0] is b                     # front of the queue: resumed first
    assert a.status is SeqStatus.FINISHED and len(a.output_ids) == 4   # A ran to its end in that step
    assert a.seq_id not in cm.seq_block_tables
    assert 0 < len(b_out) < 8
    run_to_end(engine)
    assert a.output_ids[:len(a_out)] == a_out and len(a.output_ids) == 4
    assert b.output_ids[:len(b_out)] == b_out, "the resumed request restarted instead of continuing"
    assert len(b.output_ids) == 8 and b.finish_reason == "length"
    assert not cm.seq_block_tables and cm.num_free_blocks == 3


def test_oldest_sequence_keeps_running_while_newer_ones_wait(model):
    engine = build(model, kv_tokens=16, preempt=True)                     # 4 blocks < 3 x 4
    seqs = [engine.add_request([i + 1, 5, 7, 2], max_tokens=12, temperature=0.0) for i in range(3)]
    preempted = set()
    while engine.has_unfinished():
        engine.step()
        running = {s.seq_id for s in engine.scheduler.running}
        preempted |= {s.seq_id for s in seqs if s.status is SeqStatus.WAITING and s.output_ids}
        assert seqs[0].seq_id in running or seqs[0].status is SeqStatus.FINISHED, "the oldest request was evicted"
    assert preempted == {s.seq_id for s in seqs[1:]}, "the newer requests were never preempted"
    assert engine.scheduler.preemptions >= 2
    assert all(len(s.output_ids) == 12 for s in seqs)


# --- 3. admission ------------------------------------------------------------
def test_request_longer_than_the_whole_pool_is_rejected_up_front(model):
    engine = build(model, kv_tokens=12, preempt=True)                      # 3 blocks = 12 tokens
    engine.add_request([1, 5, 7], max_tokens=6, temperature=0.0)           # 9 tokens: fine
    with pytest.raises(MemoryError):
        engine.add_request([1, 5, 7], max_tokens=30, temperature=0.0)      # 33 tokens can never finish
    assert len(engine.scheduler.waiting) == 1

    # Without preemption the same request is queued and fails only while generating.
    engine = build(model, kv_tokens=12, preempt=False)
    engine.add_request([1, 5, 7], max_tokens=30, temperature=0.0)
    with pytest.raises(MemoryError):
        run_to_end(engine)


def test_preemption_is_off_for_static_batching(model):
    engine = make_engine(model, max_seqs=2, max_len=MAX_LEN, eos_id=-1, pad_id=0,
                         block_size=BLOCK_SIZE, kv_tokens=12, preempt=True, batching_mode="static")
    assert engine.scheduler.preempt is False
    engine.add_request([1, 5, 7], max_tokens=30, temperature=0.0)          # accepted: no up-front rejection
    with pytest.raises(MemoryError):
        run_to_end(engine)
