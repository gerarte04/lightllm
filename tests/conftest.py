import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from transformers import AutoConfig, AutoTokenizer

from core.device import resolve_device
from tests.helpers import MODEL_ID, load_our_model


def pick_device():
    """LIGHTLLM_DEVICE overrides; otherwise cuda -> mps -> cpu."""
    return resolve_device()


@pytest.fixture(scope="session")
def env():
    """Shared (config, tokenizer, model, device) for all comparison tests.

    The model is loaded once per session with strict=True weight loading
    (see tests.helpers.load_our_model).
    """
    device = pick_device()
    config = AutoConfig.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_our_model(config, device)
    return config, tokenizer, model, device
