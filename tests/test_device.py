"""Device fallback chain (cuda -> mps -> cpu) and engine device plumbing.

Backend availability is monkeypatched so every branch of the chain is
testable on any host, with or without a GPU.

Run:
    pytest tests/test_device.py -v
"""

from types import SimpleNamespace

import pytest
import torch

from core import device as dev
from core.engine import make_engine
from core.model import Transformer


@pytest.fixture
def availability(monkeypatch):
    """Fake backend availability (all off by default); clears LIGHTLLM_DEVICE."""
    monkeypatch.delenv(dev.ENV_VAR, raising=False)

    def set(cuda=False, mps=False, cuda_devices=1, bf16=True):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: cuda_devices)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16)
        monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mps)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    set()
    return set


def test_auto_prefers_cuda(availability):
    availability(cuda=True, mps=True)
    assert dev.resolve_device() == torch.device("cuda")
    assert dev.resolve_device("auto") == torch.device("cuda")


def test_auto_falls_back_to_mps(availability):
    availability(cuda=False, mps=True)
    assert dev.resolve_device() == torch.device("mps")


def test_auto_falls_back_to_cpu(availability):
    availability(cuda=False, mps=False)
    assert dev.resolve_device() == torch.device("cpu")


def test_explicit_unavailable_cuda_falls_back(availability):
    availability(cuda=False, mps=True)
    with pytest.warns(RuntimeWarning):
        assert dev.resolve_device("cuda") == torch.device("mps")


def test_explicit_unavailable_mps_falls_back_to_cpu(availability):
    availability(cuda=True, mps=False)  # fallback only goes down the chain
    with pytest.warns(RuntimeWarning):
        assert dev.resolve_device("mps") == torch.device("cpu")


def test_explicit_available_device_is_kept(availability):
    availability(cuda=True, mps=True)
    assert dev.resolve_device("cpu") == torch.device("cpu")
    assert dev.resolve_device(torch.device("cuda")) == torch.device("cuda")


def test_env_override(availability, monkeypatch):
    availability(cuda=True, mps=True)
    monkeypatch.setenv(dev.ENV_VAR, "mps")
    assert dev.resolve_device() == torch.device("mps")
    assert dev.resolve_device("cpu") == torch.device("cpu")  # arg beats env


def test_env_auto(availability, monkeypatch):
    availability(cuda=True)
    monkeypatch.setenv(dev.ENV_VAR, "auto")
    assert dev.resolve_device() == torch.device("cuda")


def test_env_unavailable_falls_back(availability, monkeypatch):
    availability(cuda=False, mps=False)
    monkeypatch.setenv(dev.ENV_VAR, "cuda")
    with pytest.warns(RuntimeWarning):
        assert dev.resolve_device() == torch.device("cpu")


def test_bad_cuda_index_falls_back_to_default_cuda(availability):
    availability(cuda=True, cuda_devices=1)
    assert dev.is_available("cuda:0")
    assert not dev.is_available("cuda:1")
    with pytest.warns(RuntimeWarning):
        assert dev.resolve_device("cuda:1") == torch.device("cuda")


def test_unsupported_device_raises(availability):
    with pytest.raises(ValueError):
        dev.resolve_device("xpu")


def test_resolve_dtype(availability):
    assert dev.resolve_dtype(None) is torch.float32
    assert dev.resolve_dtype("float16") is torch.float16
    assert dev.resolve_dtype(torch.bfloat16) is torch.bfloat16


def test_bf16_unsupported_cuda_falls_back(availability):
    availability(cuda=True, bf16=False)
    with pytest.warns(RuntimeWarning):
        assert dev.resolve_dtype("bfloat16", torch.device("cuda")) is torch.float32
    assert dev.resolve_dtype("bfloat16", torch.device("cpu")) is torch.bfloat16


def test_resolve_dtype_rejects_non_float(availability):
    with pytest.raises(ValueError):
        dev.resolve_dtype("int64")
    with pytest.raises(ValueError):
        dev.resolve_dtype("not_a_dtype")


def tiny_config():
    return SimpleNamespace(
        vocab_size=32, hidden_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=32, rms_norm_eps=1e-6,
        max_position_embeddings=64, rope_theta=10000.0,
        tie_word_embeddings=True, eos_token_id=2, pad_token_id=2,
    )


def test_engine_falls_back_to_cpu_and_generates(availability):
    availability(cuda=False, mps=False)
    model = Transformer(tiny_config())
    with pytest.warns(RuntimeWarning):
        engine = make_engine(model, max_seqs=2, max_len=32, device="cuda")
    assert engine.runner.device == torch.device("cpu")
    assert engine.runner.cache.k_cache.device == torch.device("cpu")
    assert next(engine.runner.model.parameters()).device == torch.device("cpu")
    seqs = engine.generate([[1, 5, 7], [3, 9]], max_tokens=4, temperature=0.0)
    assert all(len(s.output_ids) > 0 for s in seqs)


def test_engine_keeps_model_device_when_unset(availability):
    availability(cuda=True, mps=True)
    model = Transformer(tiny_config())  # on CPU
    engine = make_engine(model, max_seqs=2, max_len=32)
    assert engine.runner.device == torch.device("cpu")
    assert engine.runner.dtype == torch.float32


def test_engine_dtype_moves_model_and_cache(availability):
    availability(cuda=False, mps=False)
    model = Transformer(tiny_config())
    engine = make_engine(model, max_seqs=2, max_len=32, device="cpu", dtype="float16")
    assert engine.runner.dtype == torch.float16
    assert next(engine.runner.model.parameters()).dtype == torch.float16
    assert engine.runner.cache.k_cache.dtype == torch.float16
    seqs = engine.generate([[1, 5, 7]], max_tokens=4, temperature=0.0)
    assert len(seqs[0].output_ids) > 0
