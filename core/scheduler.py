from collections import deque

from core.cache_manager import CacheManager
from core.sequence import Batch, BatchPhase, Sequence, SeqStatus

BATCHING_MODES = ("continuous", "static")
DEFAULT_CHUNK_SIZE = 512


class Scheduler:
    """Continuous batching: requests join the running batch as soon as they fit.

    chunk_size caps the tokens of one forward pass: every running sequence whose
    prompt is cached decodes, and the room left in the budget goes to prompts,
    one chunk per sequence and step. None runs each prompt as a whole in a
    prefill-only step.
    """

    batching_mode = "continuous"

    def __init__(self, cm: CacheManager, eos_id: int, max_context: int, max_seqs: int = None,
                 preempt: bool = False, chunk_size: int = DEFAULT_CHUNK_SIZE):
        self.cm = cm
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.eos_id = eos_id
        # Several special tokens may end a generation (e.g. Qwen3: <|endoftext|>, <|im_end|>).
        self.eos_ids = set(eos_id) if isinstance(eos_id, (list, tuple, set)) else {eos_id}
        self.max_context = max_context
        self.max_seqs = max_seqs
        # preempt: when the KV pool runs out of blocks during decode, the newest running sequences
        # are evicted and re-queued (their prefill replays prompt + output so far) instead of
        # raising MemoryError.
        self.preempt = preempt
        self.chunk_size = chunk_size
        self.preemptions = 0

    def add(self, seq: Sequence):
        """Queue the request; a prompt that already fills the context finishes at once."""
        if not seq.prompt_ids or seq.num_tokens >= self.max_context:
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "length"
            return
        if not self.cm.fits(seq):
            raise MemoryError("KV Cache OOM: the request does not fit in the KV cache on its own.")
        if self.preempt and not self.cm.fits_entire(seq, self.max_context):
            raise MemoryError("KV Cache OOM: the request's full length does not fit in the KV cache.")
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def reset(self) -> None:
        """Drop every waiting and running sequence and release their blocks (recovery after a failed step)."""
        for seq in [*self.waiting, *self.running]:
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "error"
            self.cm.free(seq.seq_id)
        self.waiting.clear()
        self.running.clear()

    def schedule(self) -> Batch:
        # Blocks the running sequences need for their next token are kept free of new admissions.
        reserve = self._reserve_room() if self.preempt else 0
        if self.chunk_size is None:
            return self._schedule_whole_prompts(reserve)
        decode, unfinished = [], []
        for seq in self.running:
            (decode if self.cm.cached_tokens(seq.seq_id) >= len(seq.prefill_ids) else unfinished).append(seq)
        budget = max(self.chunk_size - len(decode), 0)
        chunks = []
        for seq in unfinished:                       # oldest first: a started prompt is finished first
            if budget == 0:
                break
            chunks.append((seq, self._chunk(seq, budget)))
            budget -= chunks[-1][1][1]
        while self.waiting and budget > 0 and self._can_admit(self.waiting[0], reserve):
            seq = self.waiting.popleft()
            self._start(seq)
            chunks.append((seq, self._chunk(seq, budget)))
            budget -= chunks[-1][1][1]
        finished = [seq for seq, (start, length) in chunks if start + length == len(seq.prefill_ids)]
        return Batch(seqs=decode + [seq for seq, _ in chunks], phase=BatchPhase.MIXED,
                     chunks=[chunk for _, chunk in chunks], token_rows=decode + finished)

    def _schedule_whole_prompts(self, reserve: int) -> Batch:
        admitted = []
        while self.waiting and self._can_admit(self.waiting[0], reserve):
            self._start(self.waiting.popleft(), admitted)
        if admitted:
            return Batch(seqs=admitted, phase=BatchPhase.PREFILL)
        return Batch(seqs=list(self.running), phase=BatchPhase.DECODE)

    def _chunk(self, seq: Sequence, budget: int) -> tuple[int, int]:
        start = self.cm.cached_tokens(seq.seq_id)
        return start, min(len(seq.prefill_ids) - start, budget)

    def _reserve_room(self) -> int:
        """Preempt sequences from the end of `running` until every remaining one gets the block
        its next token needs; returns the number of blocks reserved this way.

        Oldest sequences are protected: when a sequence lacks a block, the newest ones are
        evicted until it gets one, and a sequence that is itself the newest is evicted instead.
        A preempted sequence goes to the front of `waiting` and replays its prompt and output.
        """
        reserve, i = 0, 0
        while i < len(self.running):
            seq = self.running[i]
            if not self.cm.needs_new_block(seq.seq_id):
                i += 1
            elif self.cm.num_free_blocks - reserve >= 1:
                reserve += 1
                i += 1
                continue
            else:
                # No free block for this sequence: evict the newest running sequences first.
                while self.cm.num_free_blocks - reserve < 1 and len(self.running) > i + 1:
                    self._preempt(self.running[-1])          # newest first
                if self.cm.num_free_blocks - reserve < 1:
                    # Nothing newer is left, so the sequence itself is the newest one: it waits
                    # (the next running sequence takes its index) and makes room for the others.
                    self._preempt(seq)
                else:
                    reserve += 1
                    i += 1
        return reserve

    def _preempt(self, seq: Sequence) -> None:
        self.cm.free(seq.seq_id)
        seq.status = SeqStatus.WAITING
        seq.resumed = True
        self.running.remove(seq)
        self.waiting.appendleft(seq)                     # most progress first
        self.preemptions += 1

    def _start(self, seq: Sequence, admitted: list[Sequence] = None):
        self.cm.allocate(seq)
        seq.status = SeqStatus.RUNNING
        self.running.append(seq)
        if admitted is not None:
            admitted.append(seq)

    def _can_admit(self, seq: Sequence, reserve: int = 0) -> bool:
        if self.max_seqs is not None and len(self.running) >= self.max_seqs:
            return False
        return self.cm.can_allocate(seq, reserve)

    def update(self, batch: Batch, next_tokens: list[int]):
        for seq, tok in zip(batch.sampled, next_tokens):
            if batch.phase is not BatchPhase.DECODE:
                seq.resumed = False                     # the (replayed) prefill is done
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
