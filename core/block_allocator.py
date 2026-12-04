from collections import deque


class BlockAllocator:
    """Free-list of physical KV blocks with reference counting (for CoW)."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free_blocks = deque(range(num_blocks))
        self.ref_counts = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    def allocate(self) -> int:
        if not self.free_blocks:
            raise MemoryError("KV Cache OOM: no free blocks available for allocation.")
        block_id = self.free_blocks.popleft()
        self.ref_counts[block_id] = 1
        return block_id

    def fork(self, block_id: int) -> int:
        """Split a block between requests (beam search / prefix sharing)."""
        self.ref_counts[block_id] += 1
        return block_id

    def free(self, block_id: int) -> None:
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self.free_blocks.append(block_id)

    def copy_on_write(self, block_id: int) -> tuple[int, bool]:
        """If a block is referenced by more than one request, allocate a new one."""
        if self.ref_counts[block_id] == 1:
            return block_id, False
        new_block_id = self.allocate()
        self.free(block_id)
        return new_block_id, True
