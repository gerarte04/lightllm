"""Optional profiler annotations used by benchmarks/bench_profiler.py.

`span(name)` is a no-op context manager until `enable()` is called, so the
serving path pays nothing for the annotations in normal operation. When
enabled, every span becomes a `torch.profiler.record_function` range whose
device time is attributed to one of the categories of the step breakdown.
"""

from contextlib import nullcontext

import torch

_ENABLED = False


def enable(flag: bool = True) -> None:
    global _ENABLED
    _ENABLED = flag


def enabled() -> bool:
    return _ENABLED


def span(name: str):
    return torch.profiler.record_function(name) if _ENABLED else nullcontext()
