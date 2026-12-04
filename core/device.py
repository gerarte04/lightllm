from __future__ import annotations

import os
import warnings

import torch

FALLBACK_CHAIN = ("cuda", "mps", "cpu")
ENV_VAR = "LIGHTLLM_DEVICE"


def is_available(device: str | torch.device) -> bool:
    """Whether torch can actually run on `device` right now."""
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        return device.index is None or device.index < torch.cuda.device_count()
    if device.type == "mps":
        return torch.backends.mps.is_built() and torch.backends.mps.is_available()
    return device.type == "cpu"


def _first_available(start: str = "cuda") -> torch.device:
    """First available backend from `start` onwards in the fallback chain."""
    for name in FALLBACK_CHAIN[FALLBACK_CHAIN.index(start):]:
        if is_available(name):
            return torch.device(name)
    return torch.device("cpu")


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        device = os.environ.get(ENV_VAR) or "auto"
    if isinstance(device, str) and device.lower() == "auto":
        return _first_available()
    device = torch.device(device)
    if device.type not in FALLBACK_CHAIN:
        raise ValueError(f"unsupported device {str(device)!r}; expected one of {FALLBACK_CHAIN}")
    if is_available(device):
        return device
    fallback = _first_available(device.type)
    warnings.warn(f"{device} is not available, falling back to {fallback}",
                  RuntimeWarning, stacklevel=2)
    return fallback


def resolve_dtype(dtype: str | torch.dtype | None,
                  device: torch.device | str | None = None) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, str):
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"unknown dtype {dtype!r}")
        dtype = resolved
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"expected a floating point torch.dtype, got {dtype!r}")
    if dtype is torch.bfloat16 and device is not None:
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            warnings.warn("bfloat16 is not supported on this CUDA device, falling back to float32",
                          RuntimeWarning, stacklevel=2)
            return torch.float32
    return dtype


def vram_stats(device: torch.device | str) -> tuple[int | None, int | None]:
    """(peak, current) bytes torch has allocated on `device`.

    cuda reports both; mps only the current value; cpu tracks nothing (None, None).
    """
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device), torch.cuda.memory_allocated(device)
    if kind == "mps" and torch.backends.mps.is_available():
        return None, torch.mps.current_allocated_memory()
    return None, None


def synchronize(device: torch.device | str) -> None:
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
