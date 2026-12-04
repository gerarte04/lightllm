from __future__ import annotations

import torch

from core.block_allocator import BlockAllocator
from core.cache import PagedKVCache
from core.sequence import Sequence


class CacheManager:
    """Owns the paged KV cache: per-sequence block tables, lengths and slot
    mapping, plus the batch tensors the ModelRunner turns into a PagedContext."""

    def __init__(self, cache: PagedKVCache, block_size: int = None, max_seqs: int = None):
        self.cache = cache
        self.block_size = block_size or cache.block_size
        self.allocator = BlockAllocator(cache.num_blocks)
        self.max_seqs = max_seqs
        self.active: set[int] = set()
        self.seq_block_tables: dict[int, list[int]] = {}
        self.seq_lengths: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free

    # --- scheduler admission ----------------------------------------------
    def can_allocate(self, seq: Sequence) -> bool:
        if self.max_seqs is not None and len(self.active) >= self.max_seqs:
            return False
        # room for the prompt plus at least one decode token
        needed = (len(seq.prompt_ids) + 1 + self.block_size - 1) // self.block_size
        return self.num_free_blocks >= needed

    def allocate(self, seq: Sequence) -> None:
        self.append_tokens(seq.seq_id, len(seq.prompt_ids))
        self.active.add(seq.seq_id)

    def free(self, seq: Sequence) -> None:
        self.free_sequence(seq.seq_id)

    # --- per-sequence block bookkeeping -----------------------------------
    def append_tokens(self, seq_id: int, num_new_tokens: int) -> list[int]:
        """Allocates blocks for new tokens and returns their slot_mapping."""
        blocks = self.seq_block_tables.setdefault(seq_id, [])
        cur_len = self.seq_lengths.get(seq_id, 0)
        slots = []

        for pos in range(cur_len, cur_len + num_new_tokens):
            logical_idx = pos // self.block_size
            block_offset = pos % self.block_size

            if logical_idx >= len(blocks):
                blocks.append(self.allocator.allocate())

            physical_block = blocks[logical_idx]
            slots.append(physical_block * self.block_size + block_offset)

        self.seq_lengths[seq_id] = cur_len + num_new_tokens
        return slots

    def free_sequence(self, seq_id: int) -> None:
        for block_id in self.seq_block_tables.pop(seq_id, []):
            self.allocator.free(block_id)
        self.seq_lengths.pop(seq_id, None)
        self.active.discard(seq_id)

    def slots_for_positions(self, seq_id: int, positions) -> list[int]:
        blocks = self.seq_block_tables[seq_id]
        bs = self.block_size
        return [blocks[p // bs] * bs + p % bs for p in positions]

    # --- batch tensor builders --------------------------------------------
    def prefill_slot_mapping(self, seq_ids: list[int], lens: list[int], device) -> torch.Tensor:
        slots: list[int] = []
        for sid, n in zip(seq_ids, lens):
            slots.extend(self.slots_for_positions(sid, range(n)))
        return torch.tensor(slots, dtype=torch.long, device=device)

    def decode_slot_mapping(self, seq_ids: list[int], n_new: int, device) -> torch.Tensor:
        slots: list[int] = []
        for sid in seq_ids:
            length = self.seq_lengths[sid]
            slots.extend(self.slots_for_positions(sid, range(length - n_new, length)))
        return torch.tensor(slots, dtype=torch.long, device=device)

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
