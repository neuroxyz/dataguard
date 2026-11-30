"""Loader wrappers that inspect batches without altering them. Framework imports are lazy."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from dataguard.core.watcher import Watcher


class _Passthrough:
    """Forwards unknown attributes to the wrapped object, so the wrapper is a drop-in."""

    _wrapped: Any
    watcher: Watcher

    def __getattr__(self, name: str) -> Any:
        # __getattr__ only runs for missing attributes; guard against recursion while
        # unpickling, when _wrapped is not set yet.
        wrapped = self.__dict__.get("_wrapped")
        if wrapped is None:
            raise AttributeError(name)
        return getattr(wrapped, name)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._wrapped!r}, role={self.watcher.role!r})"


class WatchedIterable(_Passthrough):
    """Re-iterable wrapper: every ``iter()`` starts a new epoch over the wrapped iterable."""

    def __init__(self, iterable: Any, watcher: Watcher) -> None:
        self._wrapped = iterable
        self.watcher = watcher

    def __iter__(self) -> Iterator[Any]:
        watcher = self.watcher
        watcher.start_epoch()
        for batch in self._wrapped:
            watcher.observe(batch)
            yield batch
        watcher.end_epoch()


class WatchedIterator(_Passthrough):
    """Single-pass wrapper that stays an iterator, like the iterator it wraps."""

    def __init__(self, iterator: Any, watcher: Watcher) -> None:
        self._wrapped = iterator
        self.watcher = watcher
        watcher.start_epoch()

    def __iter__(self) -> WatchedIterator:
        return self

    def __next__(self) -> Any:
        try:
            batch = next(self._wrapped)
        except StopIteration:
            self.watcher.end_epoch()
            raise
        self.watcher.observe(batch)
        return batch
