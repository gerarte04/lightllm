from __future__ import annotations

import torch

from core.block_allocator import BlockAllocator
from core.cache import PagedContext, PagedKVCache
from core.sequence import Sequence


class CacheManager:
    """Owns the paged KV cache: per-sequence block tables and lengths, plus the
    PagedContext (slot mapping, block tables, seq lens) of each batch."""

    def __init__(self, cache: PagedKVCache):
        self.cache = cache
        self.block_size = cache.block_size
        self.allocator = BlockAllocator(cache.num_blocks)
        self.seq_block_tables: dict[int, list[int]] = {}
        self.seq_lengths: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    def can_allocate(self, seq: Sequence) -> bool:
        """Room for the prompt plus at least one decode token."""
        needed = (len(seq.prompt_ids) + 1 + self.block_size - 1) // self.block_size
        return self.num_free_blocks >= needed

    def allocate(self, seq: Sequence) -> None:
        self.append_tokens(seq.seq_id, len(seq.prompt_ids))

    def append_tokens(self, seq_id: int, num_new_tokens: int) -> None:
        """Reserve the sequence's next `num_new_tokens` tokens."""
        blocks = self.seq_block_tables.setdefault(seq_id, [])
        cur_len = self.seq_lengths.get(seq_id, 0)
        for pos in range(cur_len, cur_len + num_new_tokens):
            if pos % self.block_size == 0:      # first token of a new block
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

    def block_tables(self, seq_ids: list[int], device) -> torch.Tensor:
        if not seq_ids:
            return torch.zeros((0, 0), dtype=torch.int32, device=device)
        max_blocks = max(len(self.seq_block_tables[sid]) for sid in seq_ids)
        table = torch.zeros((len(seq_ids), max_blocks), dtype=torch.int32, device=device)
        for row, sid in enumerate(seq_ids):
            blocks = self.seq_block_tables[sid]
            table[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32, device=device)
        return table

    def seq_lens(self, seq_ids: list[int], device) -> torch.Tensor:
        return torch.tensor([self.seq_lengths[sid] for sid in seq_ids],
                            dtype=torch.long, device=device)
