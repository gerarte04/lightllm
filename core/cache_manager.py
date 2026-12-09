from __future__ import annotations

import torch

from core.block_allocator import BlockAllocator, ContiguousBlockAllocator
from core.cache import PagedContext, PagedKVCache
from core.sequence import Sequence

KV_CACHE_MODES = ("paged", "contiguous")


class CacheManager:
    """Owns the paged KV cache: per-sequence block tables and lengths, plus the
    PagedContext (slot mapping, block tables, seq lens) of each batch.
    """

    def __init__(self, cache: PagedKVCache):
        self.cache = cache
        self.block_size = cache.block_size
        self.allocator = BlockAllocator(cache.num_blocks)
        self.seq_block_tables: dict[int, list[int]] = {}
        self.seq_lengths: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    def _prompt_blocks(self, seq: Sequence) -> int:
        """Blocks for the prefill plus one decode token."""
        return (len(seq.prefill_ids) + 1 + self.block_size - 1) // self.block_size

    def fits(self, seq: Sequence) -> bool:
        """The request fits in the cache even when nothing else is running."""
        return self._prompt_blocks(seq) <= self.cache.num_blocks

    def fits_entire(self, seq: Sequence, max_context: int) -> bool:
        """The whole request (prompt + max_tokens, capped by the context limit) fits in the pool alone."""
        return -(-min(seq.num_tokens + seq.sampling.max_tokens, max_context) // self.block_size) <= self.cache.num_blocks

    def can_allocate(self, seq: Sequence, reserve: int = 0) -> bool:
        """Room for the prefill plus at least one decode token, beside the `reserve` kept blocks."""
        return self.num_free_blocks - reserve >= self._prompt_blocks(seq)

    def allocate(self, seq: Sequence) -> None:
        """Reserve every block the prefill needs; seq_lengths then counts the cached tokens."""
        seq_id = seq.seq_id
        self.append_tokens(seq_id, len(seq.prefill_ids))
        self.seq_lengths[seq_id] = 0

    def cached_tokens(self, seq_id: int) -> int:
        """Tokens of the sequence that are in the cache."""
        return self.seq_lengths.get(seq_id, 0)

    def needs_new_block(self, seq_id: int, num_new_tokens: int = 1) -> bool:
        """Whether the next `num_new_tokens` tokens reach beyond the sequence's allocated blocks."""
        blocks = len(self.seq_block_tables.get(seq_id, ()))
        return -(-(self.seq_lengths.get(seq_id, 0) + num_new_tokens) // self.block_size) > blocks

    def append_tokens(self, seq_id: int, num_new_tokens: int) -> None:
        """Reserve the sequence's next `num_new_tokens` tokens (all or nothing)."""
        blocks = self.seq_block_tables.setdefault(seq_id, [])
        cur_len = self.seq_lengths.get(seq_id, 0)
        new_blocks = -(-(cur_len + num_new_tokens) // self.block_size) - len(blocks)
        if new_blocks > self.allocator.num_free:
            raise MemoryError("KV Cache OOM: no free blocks available for allocation.")
        for _ in range(new_blocks):
            blocks.append(self.allocator.allocate())
        self.seq_lengths[seq_id] = cur_len + num_new_tokens

    def free(self, seq_id: int) -> None:
        for block_id in self.seq_block_tables.pop(seq_id, []):
            self.allocator.free(block_id)
        self.seq_lengths.pop(seq_id, None)

    def _slots(self, seq_id: int, start: int, end: int) -> list[int]:
        blocks = self.seq_block_tables[seq_id]
        bs = self.block_size
        return [blocks[p // bs] * bs + p % bs for p in range(start, end)]

    def _live_blocks(self, seq_id: int) -> list[int]:
        """Blocks a decode pass has to gather for the sequence."""
        return self.seq_block_tables[seq_id]

    # --- accounting ---------------------------------------------------------
    def used_tokens(self) -> int:
        """Tokens actually stored for the live sequences."""
        return sum(self.seq_lengths.values())

    def allocated_tokens_capacity(self) -> int:
        """Token slots held by the live sequences."""
        return sum(len(blocks) for blocks in self.seq_block_tables.values()) * self.block_size

    # --- batch tensors ------------------------------------------------------
    def prefill_context(self, seq_ids: list[int], lens: list[int], device) -> PagedContext:
        """Prompt tokens (already reserved), row-major."""
        slots = [s for sid, n in zip(seq_ids, lens) for s in self._slots(sid, 0, n)]
        return PagedContext(slot_mapping=torch.tensor(slots, dtype=torch.long, device=device))

    def decode_context(self, seq_ids: list[int], n_new: int, device) -> PagedContext:
        """Last `n_new` tokens of each sequence (already reserved)."""
        slots = [s for sid in seq_ids
                 for s in self._slots(sid, self.seq_lengths[sid] - n_new, self.seq_lengths[sid])]
        return PagedContext(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
            block_tables=self.block_tables(seq_ids, device),
            seq_lens=self.seq_lens(seq_ids, device))

    def mixed_context(self, seq_ids: list[int], num_new: list[int], num_decode: int, device) -> PagedContext:
        """Chunked pass over the last `num_new` reserved tokens of each row."""
        slots, positions = [], []
        for seq_id, n in zip(seq_ids, num_new):
            end = self.seq_lengths[seq_id]
            slots += self._slots(seq_id, end - n, end)
            positions += range(end - n, end)
        ctx = PagedContext(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
            block_tables=self.block_tables(seq_ids, device),
            seq_lens=self.seq_lens(seq_ids, device),
            num_new_tokens=torch.tensor(num_new, dtype=torch.long, device=device),
            num_decode=num_decode,
            positions=torch.tensor(positions, dtype=torch.long, device=device))
        chunks = num_new[num_decode:]
        if chunks:
            ctx.chunk_width = max(chunks)
            index, flat, offset = [], [], num_decode
            for row, n in enumerate(chunks):
                index += [offset + t for t in range(n)] + [offset] * (ctx.chunk_width - n)
                flat += [row * ctx.chunk_width + t for t in range(n)]
                offset += n
            ctx.chunk_index = torch.tensor(index, dtype=torch.long, device=device).view(len(chunks), ctx.chunk_width)
            ctx.chunk_flat = torch.tensor(flat, dtype=torch.long, device=device)
        return ctx

    def block_tables(self, seq_ids: list[int], device) -> torch.Tensor:
        if not seq_ids:
            return torch.zeros((0, 0), dtype=torch.int32, device=device)
        rows = [self._live_blocks(sid) for sid in seq_ids]
        max_blocks = max(len(blocks) for blocks in rows)
        table = torch.zeros((len(seq_ids), max_blocks), dtype=torch.int32, device=device)
        for row, blocks in enumerate(rows):
            table[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32, device=device)
        return table

    def seq_lens(self, seq_ids: list[int], device) -> torch.Tensor:
        return torch.tensor([self.seq_lengths[sid] for sid in seq_ids],
                            dtype=torch.long, device=device)


class ContiguousCacheManager(CacheManager):
    """Naive contiguous KV cache over the same physical pool.

    A sequence gets one run of consecutive blocks covering its maximum length
    `reserved_len = min(prompt_len + max_tokens, max_model_len)`, reserved in full
    when it is admitted; nothing is allocated while it generates. The run is
    contiguous, so its block table is fixed from the start and the attention
    path is the paged one.
    """

    def __init__(self, cache: PagedKVCache, max_model_len: int):
        super().__init__(cache)
        self.max_model_len = max_model_len
        self.allocator = ContiguousBlockAllocator(cache.num_blocks)
        self.seq_reserved: dict[int, int] = {}       # seq_id -> reserved_len

    def reserved_len(self, seq: Sequence) -> int:
        return min(len(seq.prompt_ids) + seq.sampling.max_tokens, self.max_model_len)

    def _blocks_for(self, seq: Sequence) -> int:
        return -(-self.reserved_len(seq) // self.block_size)     # ceil

    def fits(self, seq: Sequence) -> bool:
        return self._blocks_for(seq) <= self.cache.num_blocks

    def can_allocate(self, seq: Sequence, reserve: int = 0) -> bool:
        return self.allocator.can_allocate(self._blocks_for(seq))

    def allocate(self, seq: Sequence) -> None:
        num_blocks = self._blocks_for(seq)
        start = self.allocator.allocate(num_blocks)
        self.seq_block_tables[seq.seq_id] = list(range(start, start + num_blocks))
        self.seq_lengths[seq.seq_id] = 0
        self.seq_reserved[seq.seq_id] = self.reserved_len(seq)

    def append_tokens(self, seq_id: int, num_new_tokens: int) -> None:
        """Advance within the reservation; never allocates."""
        cur_len = self.seq_lengths.get(seq_id, 0)
        if cur_len + num_new_tokens > len(self.seq_block_tables[seq_id]) * self.block_size:
            raise MemoryError("KV Cache OOM: sequence grew beyond its contiguous reservation.")
        self.seq_lengths[seq_id] = cur_len + num_new_tokens

    def free(self, seq_id: int) -> None:
        blocks = self.seq_block_tables.pop(seq_id, [])
        self.seq_lengths.pop(seq_id, None)
        self.seq_reserved.pop(seq_id, None)
        if blocks:
            self.allocator.free(blocks[0], len(blocks))

    def _live_blocks(self, seq_id: int) -> list[int]:
        """Only the blocks holding real tokens; the reservation stays out of attention."""
        used = -(-self.seq_lengths[seq_id] // self.block_size)
        return self.seq_block_tables[seq_id][:used]

    def allocated_tokens_capacity(self) -> int:
        return sum(self.seq_reserved.values())
