from collections import deque

from core.cache_manager import CacheManager
from core.sequence import Batch, BatchPhase, Sequence, SeqStatus


class Scheduler:
    def __init__(self, cm: CacheManager, eos_id: int, max_context: int, max_seqs: int = None):
        self.cm = cm
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.eos_id = eos_id
        self.max_context = max_context
        self.max_seqs = max_seqs

    def add(self, seq: Sequence):
        """Queue the request; a prompt that already fills the context finishes at once."""
        if not seq.prompt_ids or seq.num_tokens >= self.max_context:
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "length"
        else:
            self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Batch:
        admitted = []
        while self.waiting and self._can_admit(self.waiting[0]):
            seq = self.waiting.popleft()
            self.cm.allocate(seq)
            seq.status = SeqStatus.RUNNING
            admitted.append(seq)
            self.running.append(seq)

        if admitted:
            return Batch(seqs=admitted, phase=BatchPhase.PREFILL)
        return Batch(seqs=list(self.running), phase=BatchPhase.DECODE)

    def _can_admit(self, seq: Sequence) -> bool:
        if self.max_seqs is not None and len(self.running) >= self.max_seqs:
            return False
        return self.cm.can_allocate(seq)

    def update(self, batch: Batch, next_tokens: list[int]):
        for seq, tok in zip(batch.seqs, next_tokens):
            seq.output_ids.append(int(tok))
            if tok == self.eos_id:
                seq.finish_reason = "stop"
            elif len(seq.output_ids) >= seq.sampling.max_tokens or seq.num_tokens >= self.max_context:
                seq.finish_reason = "length"
            if seq.finish_reason:
                seq.status = SeqStatus.FINISHED
                self.cm.free(seq.seq_id)
        self.running = [s for s in self.running if s.status is not SeqStatus.FINISHED]
