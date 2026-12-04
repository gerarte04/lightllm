"""Engine hooks added for the benchmark pipeline (benchmarks/, scripts/run_all_benchmarks.sh).

Covers: `ignore_eos`, stopping on several EOS tokens, the KV pool budget
(kv_tokens), last-position-only prefill logits (logits_to_keep), the optional
profiler annotations and the sharded checkpoint loader.

Run:
    pytest tests/test_benchmark_hooks.py -v
"""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from core import profiling
from core.api import create_app, eos_token_ids, safetensors_files
from core.cache import PagedKVCache
from core.cache_manager import CacheManager
from core.engine import make_engine
from core.model import Transformer
from core.sequence import SeqStatus
from tests.test_device import tiny_config


def test_ignore_eos_keeps_generating():
    model = Transformer(tiny_config())
    engine = make_engine(model, max_seqs=2, max_len=32, eos_id=7, pad_id=0)
    seq = engine.add_request([1, 2, 3], max_tokens=6, temperature=0.0, ignore_eos=True)
    # force the sampled token to the EOS id
    engine.runner._sample = lambda seqs, logits, history=None: [7] * len(seqs)
    while seq.status is not SeqStatus.RUNNING and not seq.output_ids:
        engine.step()
    assert seq.output_ids[-1] == 7 and seq.status is SeqStatus.RUNNING
    run_to_end(engine)
    assert len(seq.output_ids) == 6 and seq.finish_reason == "length"


def test_stops_on_every_eos_token():
    model = Transformer(tiny_config())
    engine = make_engine(model, max_seqs=2, max_len=32, eos_id=[7, 9], pad_id=0)
    seq = engine.add_request([1, 2, 3], max_tokens=6, temperature=0.0)
    engine.runner._sample = lambda seqs, logits, history=None: [9] * len(seqs)
    engine.step()
    assert seq.output_ids == [9] and seq.status is SeqStatus.FINISHED and seq.finish_reason == "stop"


def run_to_end(engine):
    while engine.has_unfinished():
        engine.step()


def test_kv_tokens_sizes_the_pool():
    cache = PagedKVCache(num_layers=1, num_blocks=10, block_size=4, num_kv_heads=1, head_dim=2)
    assert cache.num_blocks == 10
    model = Transformer(tiny_config())
    engine = make_engine(model, max_seqs=8, max_len=64, eos_id=-1, block_size=4, kv_tokens=18)   # ceil(18/4)
    assert engine.runner.cache.num_blocks == 5                                  # instead of 8 * 16 blocks
    default = make_engine(model, max_seqs=8, max_len=64, eos_id=-1, block_size=4)
    assert default.runner.cache.num_blocks == 8 * 16


def test_logits_to_keep_matches_full_logits():
    torch.manual_seed(0)
    model = Transformer(tiny_config()).eval()
    x = torch.randint(0, 20, (2, 9))
    with torch.no_grad():
        full = model(x)
        last = model(x, logits_to_keep=1)
    assert full.shape == (2, 9, tiny_config().vocab_size) and last.shape == (2, 1, tiny_config().vocab_size)
    assert torch.allclose(full[:, -1:, :], last)


def test_prefill_logits_with_paged_cache_match_clean_pass():
    torch.manual_seed(0)
    model = Transformer(tiny_config()).eval()
    ids = torch.randint(0, 20, (3, 12))
    cfg = tiny_config()
    cache = PagedKVCache(num_layers=cfg.num_hidden_layers, num_blocks=9, block_size=4,
                         num_kv_heads=cfg.num_key_value_heads,
                         head_dim=cfg.hidden_size // cfg.num_attention_heads)
    cm = CacheManager(cache)
    for sid in range(3):
        cm.append_tokens(sid, 12)
    ctx = cm.prefill_context([0, 1, 2], [12, 12, 12], "cpu")
    with torch.no_grad():
        ref = model(ids)[:, -1, :]
        got = model(ids, cache=cache, ctx=ctx, logits_to_keep=1)[:, -1, :]
    assert torch.allclose(ref, got, atol=1e-5)


def test_profiler_spans_are_opt_in():
    assert not profiling.enabled()
    with profiling.span("x") as span:
        assert span is None                                   # nullcontext: nothing enters the scope
    profiling.enable()
    try:
        with profiling.span("y"):
            assert torch.profiler.record_function.__name__ == "record_function"
        assert profiling.enabled()
    finally:
        profiling.enable(False)
    assert not profiling.enabled()


@pytest.mark.parametrize("stream", [False, True])
def test_api_ignore_eos_and_usage(env, stream):
    _, tokenizer, model, _ = env
    app = create_app(model, tokenizer, max_seqs=2, max_len=256, kv_tokens=2048,
                      eos_id=eos_token_ids("Qwen/Qwen3-0.6B", tokenizer))
    payload = {"prompt": "The end.", "max_tokens": 5, "temperature": 0.0, "ignore_eos": True}
    with TestClient(app) as client:
        if not stream:
            body = client.post("/v1/completions", json=payload).json()
            assert body["usage"]["completion_tokens"] == 5
            assert body["choices"][0]["finish_reason"] == "length"
            return
        pieces, finish = [], None
        with client.stream("POST", "/v1/completions", json={**payload, "stream": True}) as resp:
            assert resp.headers["content-type"].startswith("text/event-stream")
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                choice = json.loads(data)["choices"][0]
                pieces.append(choice["text"])
                finish = choice["finish_reason"] or finish
        assert finish == "length"


def test_sharded_checkpoint_is_detected():
    try:
        shards = safetensors_files("Qwen/Qwen3-8B")
    except Exception as e:                       # offline / rate limited
        pytest.skip(f"Hugging Face Hub unreachable: {e}")
    assert len(shards) == 5 and all(s.endswith(".safetensors") for s in shards)


def test_tiny_meta_load_preserves_layout():
    """The loader's meta-init trick: parameters come from the state dict, buffers are rebuilt."""
    from core.api import load_model
    model, _, _ = load_model("Qwen/Qwen3-0.6B", "cpu", "float32")
    assert model.model.cos.device.type == "cpu" and model.lm_head.weight.device.type == "cpu"
    assert not any(p.is_meta for p in model.parameters())
    assert model.lm_head.weight is model.model.embed_tokens.weight      # Qwen3-0.6B ties embeddings
