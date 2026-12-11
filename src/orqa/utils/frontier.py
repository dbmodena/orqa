"""The discovery BFS frontier, shared by both discovery pipelines."""

from collections import deque
from typing import Hashable, Iterable


class Frontier:
    """Datasets waiting to be visited, first in, first out.

    Replaces a ``set`` popped with ``set.pop()``: string hashing is salted
    per process, so the visit order changed from run to run, and with it
    which side of a pair was checked first. An entry is queued once: adding
    it again, even after it was popped, does nothing (the caller skips
    visited datasets anyway).
    """

    def __init__(self, entries: Iterable[Hashable] = ()):
        self._queue: deque = deque()
        self._seen: set = set()
        for entry in entries:
            self.add(entry)

    def add(self, entry: Hashable) -> None:
        if entry not in self._seen:
            self._seen.add(entry)
            self._queue.append(entry)

    def pop(self):
        return self._queue.popleft()

    def __len__(self) -> int:
        return len(self._queue)

    def __bool__(self) -> bool:
        return bool(self._queue)
