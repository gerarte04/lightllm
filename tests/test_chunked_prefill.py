"""Chunked prefill (continuous batching): a prompt is run in chunks of at most
chunk_size tokens, mixed with the decode rows in one forward pass.

Run:
    pytest tests/test_chunked_prefill.py -v
"""

import json

import pytest
from fastapi.testclient import TestClient

from core.api import create_app
from core.engine import make_engine
from core.model import Transformer
from core.sequence import BatchPhase, SeqStatus
from tests.test_device import tiny_config

MAX_LEN = 120
PROMPTS = [[i + 1, 5, 7, 2, 3, 8] * (i + 1) for i in range(6)]      # 6..36 tokens


def build(model, chunk_size, kv_cache_mode="paged", **kwargs):
    return make_engine(model, max_seqs=4, max_len=MAX_LEN, eos_id=-1, pad_id=0, block_size=4,
                       chunk_size=chunk_size, kv_cache_mode=kv_cache_mode, **kwargs)


def run(engine):
    batches = []
    while engine.has_unfinished():
        batch = engine.step()
        if batch is not None:
            batches.append(batch)
    return batches


def reference(model, kv_cache_mode):
    engine = build(model, None, kv_cache_mode)
    seqs = [engine.add_request(p, max_tokens=20, temperature=0.0) for p in PROMPTS]
    run(engine)
    return [s.output_ids for s in seqs]


@pytest.fixture(scope="module")
def model():
    import torch
    torch.manual_seed(0)
    return Transformer(tiny_config()).eval()


@pytest.mark.parametrize("kv_cache_mode", ["paged", "contiguous"])
@pytest.mark.parametrize("chunk_size", [1, 3, 7, 512])
def test_chunked_prompts_generate_the_unchunked_tokens(model, kv_cache_mode, chunk_size):
    refs = reference(model, kv_cache_mode)
    engine = build(model, chunk_size, kv_cache_mode)
    seqs = [engine.add_request(p, max_tokens=20, temperature=0.0) for p in PROMPTS]
    run(engine)

    assert [s.output_ids for s in seqs] == refs
    assert all(s.finish_reason == "length" for s in seqs)
    cm = engine.runner.cm
    assert not cm.seq_block_tables and cm.num_free_blocks == engine.runner.cache.num_blocks


def test_every_step_stays_within_the_token_budget(model):
    chunk_size = 7
    engine = build(model, chunk_size)
    seqs = [engine.add_request(p, max_tokens=30, temperature=0.0) for p in PROMPTS]
    batches = run(engine)

    seen = {seq.seq_id: [] for seq in seqs}
    mixed = False
    for batch in batches:
        if batch.phase is not BatchPhase.MIXED:
            continue
        mixed = True
        for seq, (start, length) in zip(batch.seqs[batch.num_decode:], batch.chunks):
            assert 0 < length <= chunk_size
            seen[seq.seq_id][start:start + length] = seq.prefill_ids[start:start + length]
            finished = start + length == len(seq.prefill_ids)
            assert (seq in batch.sampled) == finished
        assert batch.num_decode + sum(length for _, length in batch.chunks) <= max(chunk_size, batch.num_decode)
    assert mixed
    assert all(seen[seq.seq_id] == seq.prompt_ids for seq in seqs)


def test_decode_rows_run_beside_every_chunk(model):
    engine = build(model, 8)                                   # 8 - 3 decode tokens = 5 per chunk
    decoding = [engine.add_request([1, 2], max_tokens=200, temperature=0.0) for _ in range(3)]
    while not all(s.output_ids for s in decoding):
        engine.step()
    long = engine.add_request([9] * 23, max_tokens=200, temperature=0.0)
    n0, n_start = len(decoding[0].output_ids), len(decoding[0].output_ids)
    while not long.output_ids:
        batch = engine.step()
        assert batch.phase is BatchPhase.MIXED
        assert batch.seqs[:batch.num_decode] == decoding and batch.seqs[batch.num_decode:] == [long]
        assert batch.sampled == decoding + ([long] if long in batch.sampled else [])   # the last chunk samples
        n0 += 1
        assert len(decoding[0].output_ids) == n0                  # one token per step
    assert len(long.output_ids) == 1 and n0 - n_start == 5         # 23 tokens: 5 chunks


def test_decode_tokens_share_the_budget(model):
    engine = build(model, 6)
    decoding = [engine.add_request([1, 2], max_tokens=200, temperature=0.0) for _ in range(3)]
    while not all(s.output_ids for s in decoding):
        engine.step()
    long = engine.add_request([9] * 20, max_tokens=200, temperature=0.0)
    while engine.runner.cm.cached_tokens(long.seq_id) < len(long.prompt_ids):
        batch = engine.step()
        assert batch.seqs[:batch.num_decode] == decoding
        assert 0 < sum(length for _, length in batch.chunks) <= 6 - 3

    engine = build(model, 1)                                   # fewer tokens in the budget than decode rows
    decoding = [engine.add_request([1, 2], max_tokens=4, temperature=0.0) for _ in range(3)]
    long = engine.add_request([9] * 5, max_tokens=4, temperature=0.0)
    batches = run(engine)
    assert [len(s.output_ids) for s in decoding] == [4, 4, 4] and len(long.output_ids) == 4
    assert any(b.phase is BatchPhase.MIXED and b.chunks == [] for b in batches)


def test_started_prompt_is_finished_before_new_requests(model):
    engine = build(model, 4, kv_tokens=56)                     # 14 blocks: the long prompt takes 6
    first = engine.add_request([9] * 23, max_tokens=12, temperature=0.0)
    batch = engine.step()
    assert batch.seqs == [first] and batch.chunks == [(0, 4)]
    second = engine.add_request([1, 2], max_tokens=12, temperature=0.0)
    chunks_of = {first.seq_id: 1, second.seq_id: 0}
    while engine.has_unfinished():
        batch = engine.step()
        for seq, _ in zip(batch.seqs[batch.num_decode:], batch.chunks):
            chunks_of[seq.seq_id] += 1
    assert chunks_of == {first.seq_id: 6, second.seq_id: 2}
    assert len(first.output_ids) == len(second.output_ids) == 12


def test_preempted_sequence_replays_in_chunks(model):
    prompts, max_tokens = [[1, 5, 7, 2], [3, 9, 4, 6], [8, 2, 5, 1], [7, 4, 0, 3]], 20
    engine = build(model, None, kv_tokens=48, preempt=True)
    seqs = [engine.add_request(p, max_tokens=max_tokens, temperature=0.0) for p in prompts]
    run(engine)
    refs = [s.output_ids for s in seqs]

    engine = build(model, 8, kv_tokens=48, preempt=True)
    seqs = [engine.add_request(p, max_tokens=max_tokens, temperature=0.0) for p in prompts]
    run(engine)
    assert engine.scheduler.preemptions > 0
    assert [s.output_ids for s in seqs] == refs


def test_static_batching_runs_prompts_whole(model):
    engine = make_engine(model, max_seqs=2, max_len=MAX_LEN, eos_id=-1, pad_id=0, block_size=4,
                         chunk_size=1, batching_mode="static")
    assert engine.scheduler.chunk_size is None
    batches = []
    engine.add_request(PROMPTS[5], max_tokens=6, temperature=0.0)
    while engine.has_unfinished():
        batch = engine.step()
        if batch is not None:
            batches.append(batch)
    assert [b.phase for b in batches] == [BatchPhase.PREFILL] + [BatchPhase.DECODE] * 5


def test_chunked_api_matches_unchunked_api(env):
    _, tokenizer, model, device = env
    prompts = ["Write a short story about a lighthouse keeper who finds a message in a bottle "
               "and decides to sail out to answer it.", "Hello"]
    payload = {"prompt": prompts[0], "max_tokens": 16, "temperature": 0.0}
    texts, streams = {}, {}
    for chunk_size in (None, 8):
        app = create_app(model, tokenizer, max_seqs=4, max_len=256, chunk_size=chunk_size,
                         eos_id=tokenizer.eos_token_id)
        with TestClient(app) as client:
            responses = [client.post("/v1/completions", json={"prompt": p, "max_tokens": n, "temperature": 0.0})
                          for p, n in ((prompts[0], 16), (prompts[1], 24))]
            assert all(r.status_code == 200 for r in responses)
            texts[chunk_size] = [r.json()["choices"][0]["text"] for r in responses]
            with client.stream("POST", "/v1/completions", json={**payload, "stream": True}) as resp:
                streams[chunk_size] = "".join(
                    json.loads(line[5:])["choices"][0]["text"] for line in resp.iter_lines()
                    if line.startswith("data:") and line != "data: [DONE]")
    assert texts[8] == texts[None] and streams[8] == streams[None] == texts[8][0]
