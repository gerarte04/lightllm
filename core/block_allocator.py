from collections import deque


class BlockAllocator:
    """Free-list of physical KV blocks."""

    def __init__(self, num_blocks: int):
        self.free_blocks = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    def allocate(self) -> int:
        if not self.free_blocks:
            raise MemoryError("KV Cache OOM: no free blocks available for allocation.")
        return self.free_blocks.popleft()

    def free(self, block_id: int) -> None:
        self.free_blocks.append(block_id)
