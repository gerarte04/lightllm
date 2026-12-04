"""Shared helpers for the model-comparison tests.

Model loading / cache allocation utilities formerly lived in
scripts/compare_logits_with_hf.py and scripts/compare_logits_with_cache.py.
"""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from core.cache import PagedKVCache, PagedContext
from core.cache_manager import CacheManager
from core.device import synchronize
from core.model import Transformer, get_head_dim

MODEL_ID = "Qwen/Qwen3-0.6B"


def load_our_model(config, device):
    """Instantiate core.model.Transformer and load HF weights with strict=True."""
    model = Transformer(config)

    weights_path = hf_hub_download(MODEL_ID, "model.safetensors")
    state_dict = load_file(weights_path)

    # Qwen3-0.6B ties input/output embeddings. The checkpoint usually ships
    # lm_head.weight, but if it is omitted our model ties them too; supply the
    # key so that strict=True loading sees exactly the same set of parameters.
    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    incompatible = model.load_state_dict(state_dict, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    return model.to(device=device, dtype=torch.float32).eval()


def make_cache(config, batch_size: int, max_len: int, device,
               dtype=torch.float32, block_size: int = 16) -> PagedKVCache:
    """Allocate a paged KV cache sized for `batch_size` rows of up to `max_len`."""
    num_blocks = batch_size * ((max_len + block_size - 1) // block_size)
    return PagedKVCache(
        num_layers=config.num_hidden_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_kv_heads=config.num_key_value_heads,
        head_dim=get_head_dim(config),
        dtype=dtype,
        device=device,
    )


def make_manager(cache: PagedKVCache) -> CacheManager:
    return CacheManager(cache)


def prefill_context(manager: CacheManager, seq_ids: list[int], lens: list[int], device) -> PagedContext:
    """Reserve prompt blocks for each row and build a prefill PagedContext."""
    for sid, n in zip(seq_ids, lens):
        manager.append_tokens(sid, n)
    return manager.prefill_context(seq_ids, lens, device)


def decode_context(manager: CacheManager, seq_ids: list[int], n_new: int, device) -> PagedContext:
    """Reserve `n_new` tokens per row and build a decode PagedContext."""
    for sid in seq_ids:
        manager.append_tokens(sid, n_new)
    return manager.decode_context(seq_ids, n_new, device)


def sync(device):
    synchronize(device)
