import threading

import torch

from core.device import vram_stats
from core.model import Transformer
from core.profiling import span
from core.runner import ModelRunner
from core.scheduler import BATCHING_MODES, DEFAULT_CHUNK_SIZE, Scheduler, StaticScheduler
from core.sequence import Batch, SamplingParams, Sequence


class Engine:
    """Generation loop: schedule -> run -> update, with continuous or static batching.

    `step` and `get_memory_stats` share a lock so the statistics never observe a
    half-finished step when the API server reads them from another thread.
    """

    def __init__(self, scheduler: Scheduler, runner: ModelRunner):
        self.scheduler = scheduler
        self.runner = runner
        self._next_id = 0
        self._lock = threading.Lock()

    @property
    def batching_mode(self) -> str:
        return self.scheduler.batching_mode

    def add_request(self, prompt_ids, **sampling) -> Sequence:
        seq = Sequence(seq_id=self._next_id, prompt_ids=list(prompt_ids),
                       sampling=SamplingParams(**sampling))
        self._next_id += 1
        self.scheduler.add(seq)
        return seq

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def step(self) -> Batch | None:
        with self._lock:
            with span("schedule"):
                batch = self.scheduler.schedule()
            if not batch.seqs:
                return None
            next_tokens = self.runner.run(batch)
            with span("update"):
                self.scheduler.update(batch, next_tokens)
            return batch

    def reset(self) -> None:
        """Abandon every request (after a step failed); the engine can then serve new ones."""
        with self._lock:
            self.scheduler.reset()

    def generate(self, prompts, **sampling) -> list[Sequence]:
        seqs = [self.add_request(p, **sampling) for p in prompts]
        while self.has_unfinished():
            self.step()
        return seqs

    def get_memory_stats(self) -> dict:
        """KV-cache accounting for the live requests (served by GET /debug/memory).

        `*_tokens` count tokens; `*_kv_bytes` multiply them by the K+V bytes of one
        token. VRAM figures come from torch on cuda (peak + current) and mps
        (current only); they are None where the backend reports nothing.
        """
        with self._lock:
            cm = self.runner.cm
            used = cm.used_tokens()
            capacity = cm.allocated_tokens_capacity()
            active = len(self.scheduler.running)
            waiting = len(self.scheduler.waiting)
        peak_vram, current_vram = vram_stats(self.runner.device)
        bytes_per_token = self.runner.cache.bytes_per_token
        return {
            "kv_cache_mode": self.runner.kv_cache_mode,
            "batching_mode": self.batching_mode,
            "active_requests": active,
            "waiting_requests": waiting,
            "preemptions": self.scheduler.preemptions,
            "used_tokens": used,
            "allocated_tokens_capacity": capacity,
            "used_kv_bytes": used * bytes_per_token,
            "allocated_kv_bytes": capacity * bytes_per_token,
            "kv_waste_ratio": (capacity - used) / capacity if capacity else 0.0,
            "peak_vram_bytes": peak_vram,
            "current_vram_bytes": current_vram,
        }


def make_engine(
        model: Transformer,
        max_seqs: int,
        max_len: int = None,
        eos_id: int = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
        pad_id: int = None,
        block_size: int = 16,
        batching_mode: str = "continuous",
        kv_cache_mode: str = "paged",
        kv_tokens: int = None,
        preempt: bool = False,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        ) -> Engine:
    """device=None keeps the model's device; "auto" or an unavailable device falls back cuda -> mps -> cpu.

    batching_mode: "continuous" | "static"; kv_cache_mode: "paged" | "contiguous";
    kv_tokens: optional KV pool budget in tokens (default: max_seqs * max_len);
    eos_id: one token id or a collection of them;
    chunk_size: token budget of one forward pass in continuous batching (see Scheduler);
        None runs every prompt whole. Static batching always runs prompts whole;
        preempt: continuous batching only; off by default so that an exhausted paged KV pool
        still raises MemoryError (the benchmarks measure that point). When on, the newest
        running sequences are evicted and re-queued instead, and a request whose full length
        cannot fit in the pool alone is rejected (MemoryError) when it is submitted.
    """
    if batching_mode not in BATCHING_MODES:
        raise ValueError(f"unknown batching mode {batching_mode!r}; expected one of {BATCHING_MODES}")
    eos_id = getattr(model.config, "eos_token_id", 2) if eos_id is None else eos_id
    runner = ModelRunner(model, max_seqs, max_len=max_len, device=device, dtype=dtype,
                         pad_id=pad_id, block_size=block_size, kv_cache_mode=kv_cache_mode,
                         kv_tokens=kv_tokens)
    scheduler_cls = StaticScheduler if batching_mode == "static" else Scheduler
    chunk_size = chunk_size if batching_mode == "continuous" else None
    scheduler = scheduler_cls(runner.cm, eos_id=eos_id, max_context=runner.max_len, max_seqs=max_seqs,
                              preempt=preempt and batching_mode == "continuous", chunk_size=chunk_size)
    return Engine(scheduler, runner)
