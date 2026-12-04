from bisect import bisect_left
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


class ContiguousBlockAllocator:
    """First-fit allocator over runs of consecutive physical blocks.

    A request needs one contiguous run, so free blocks scattered between live
    requests stay unusable (external fragmentation), unlike BlockAllocator.
    `free_runs` holds disjoint, non-touching [start, length) runs sorted by start.
    """

    def __init__(self, num_blocks: int):
        self.free_runs: list[list[int]] = [[0, num_blocks]] if num_blocks > 0 else []
        self._num_free = num_blocks

    @property
    def num_free(self) -> int:
        return self._num_free

    def _find(self, num_blocks: int) -> int | None:
        """Start of the first free run at least `num_blocks` long."""
        for start, length in self.free_runs:
            if length >= num_blocks:
                return start
        return None

    def can_allocate(self, num_blocks: int) -> bool:
        return self._find(num_blocks) is not None

    def allocate(self, num_blocks: int) -> int:
        """Reserve a run of `num_blocks` consecutive blocks; returns its first block id."""
        start = self._find(num_blocks)
        if start is None:
            raise MemoryError("KV Cache OOM: no contiguous run of "
                              f"{num_blocks} blocks ({self._num_free} free in total).")
        runs = self.free_runs
        i = bisect_left(runs, start, key=lambda run: run[0])
        runs[i][0] += num_blocks
        runs[i][1] -= num_blocks
        if runs[i][1] == 0:
            del runs[i]
        self._num_free -= num_blocks
        return start

    def free(self, start: int, num_blocks: int) -> None:
        runs = self.free_runs
        i = bisect_left(runs, start, key=lambda run: run[0])    # first run starting at or after `start`
        if i > 0 and runs[i - 1][0] + runs[i - 1][1] == start:
            runs[i - 1][1] += num_blocks                         # merge into the left neighbour
        else:
            runs.insert(i, [start, num_blocks])
            i += 1
        if i < len(runs) and runs[i - 1][0] + runs[i - 1][1] == runs[i][0]:
            runs[i - 1][1] += runs[i][1]                         # merge with the right neighbour
            del runs[i]
        self._num_free += num_blocks
