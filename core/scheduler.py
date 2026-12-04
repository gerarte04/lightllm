from collections import deque

from core.cache_manager import CacheManager
from core.sequence import Batch, BatchPhase, Sequence, SeqStatus

BATCHING_MODES = ("continuous", "static")


class Scheduler:
    """Continuous batching: requests join the running batch as soon as they fit."""

    batching_mode = "continuous"

    def __init__(self, cm: CacheManager, eos_id: int, max_context: int, max_seqs: int = None):
        self.cm = cm
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.eos_id = eos_id
        # Several special tokens may end a generation (e.g. Qwen3: <|endoftext|>, <|im_end|>).
        self.eos_ids = set(eos_id) if isinstance(eos_id, (list, tuple, set)) else {eos_id}
        self.max_context = max_context
        self.max_seqs = max_seqs

    def add(self, seq: Sequence):
        """Queue the request; a prompt that already fills the context finishes at once."""
        if not seq.prompt_ids or seq.num_tokens >= self.max_context:
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "length"
            return
        if not self.cm.fits(seq):
            raise MemoryError("KV Cache OOM: the request does not fit in the KV cache on its own.")
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Batch:
        admitted = []
        while self.waiting and self._can_admit(self.waiting[0]):
            self._start(self.waiting.popleft(), admitted)
        if admitted:
            return Batch(seqs=admitted, phase=BatchPhase.PREFILL)
        return Batch(seqs=list(self.running), phase=BatchPhase.DECODE)

    def _start(self, seq: Sequence, admitted: list[Sequence]):
        self.cm.allocate(seq)
        seq.status = SeqStatus.RUNNING
        admitted.append(seq)
        self.running.append(seq)

    def _can_admit(self, seq: Sequence) -> bool:
        if self.max_seqs is not None and len(self.running) >= self.max_seqs:
            return False
        return self.cm.can_allocate(seq)

    def update(self, batch: Batch, next_tokens: list[int]):
        for seq, tok in zip(batch.seqs, next_tokens):
            if self._record(seq, tok):
                self.cm.free(seq.seq_id)
        self.running = [s for s in self.running if s.status is not SeqStatus.FINISHED]

    def _record(self, seq: Sequence, tok: int) -> bool:
        """Append the sampled token; True if the sequence just finished."""
        seq.output_ids.append(int(tok))
        if tok in self.eos_ids and not seq.sampling.ignore_eos:
            seq.finish_reason = "stop"
        elif len(seq.output_ids) >= seq.sampling.max_tokens or seq.num_tokens >= self.max_context:
            seq.finish_reason = "length"
        if seq.finish_reason:
            seq.status = SeqStatus.FINISHED
            return True
        return False


class StaticScheduler(Scheduler):
    """Static batching: a batch is formed only when no batch is running, then runs to completion.

    Requests are admitted from `waiting` only while nothing is running. The batch
    then decodes until its longest request finishes; rows that finish earlier stop
    generating but keep their row and their KV slots until the whole batch is done.
    """

    batching_mode = "static"

    def schedule(self) -> Batch:
        if self.running:                       # barrier: no admission while a batch is alive
            return Batch(seqs=list(self.running), phase=BatchPhase.DECODE)
        admitted = []
        while self.waiting and self._can_admit(self.waiting[0]):
            self._start(self.waiting.popleft(), admitted)
        return Batch(seqs=admitted, phase=BatchPhase.PREFILL)

    def update(self, batch: Batch, next_tokens: list[int]):
        for seq, tok in zip(batch.seqs, next_tokens):
            if seq.status is not SeqStatus.FINISHED:
                self._record(seq, tok)
        if all(s.status is SeqStatus.FINISHED for s in self.running):
            for seq in self.running:          # the batch is over: release every row at once
                self.cm.free(seq.seq_id)
            self.running = []
