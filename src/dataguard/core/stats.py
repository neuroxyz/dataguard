"""Running statistics and the per-session state store shared by checks."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")


class RunningStats:
    """Streaming per-channel mean, variance, min and max (Welford / Chan et al. merge).

    Each update takes a 2-D array of shape ``(n, channels)``; rows are observations.
    """

    def __init__(self) -> None:
        self.n = 0
        self.mean: np.ndarray[Any, Any] = np.zeros(0)
        self._m2: np.ndarray[Any, Any] = np.zeros(0)
        self.min: np.ndarray[Any, Any] = np.zeros(0)
        self.max: np.ndarray[Any, Any] = np.zeros(0)
        self.batches = 0

    def update(self, values: np.ndarray[Any, Any]) -> None:
        """Merge a batch of observations of shape ``(n, channels)`` or ``(n,)``."""
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        x = x[np.isfinite(x).all(axis=1)]
        if x.shape[0] == 0:
            return
        n_b = x.shape[0]
        mean_b = x.mean(axis=0)
        m2_b = ((x - mean_b) ** 2).sum(axis=0)
        if self.n == 0 or self.mean.shape != mean_b.shape:
            self.n, self.mean, self._m2 = n_b, mean_b, m2_b
            self.min, self.max = x.min(axis=0), x.max(axis=0)
        else:
            total = self.n + n_b
            delta = mean_b - self.mean
            self.mean = self.mean + delta * n_b / total
            self._m2 = self._m2 + m2_b + delta**2 * self.n * n_b / total
            self.n = total
            self.min = np.minimum(self.min, x.min(axis=0))
            self.max = np.maximum(self.max, x.max(axis=0))
        self.batches += 1

    @property
    def var(self) -> np.ndarray[Any, Any]:
        """Population variance per channel."""
        if self.n == 0:
            return np.zeros_like(self.mean)
        return np.asarray(self._m2 / self.n)

    @property
    def std(self) -> np.ndarray[Any, Any]:
        """Population standard deviation per channel."""
        return np.asarray(np.sqrt(self.var))

    @property
    def stderr(self) -> np.ndarray[Any, Any]:
        """Standard error of the mean per channel."""
        if self.n < 2:
            return np.full_like(self.mean, np.inf)
        return np.asarray(np.sqrt(self._m2 / (self.n - 1) / self.n))


class StateStore:
    """Namespaced, thread-safe store for state that checks keep across batches."""

    def __init__(self) -> None:
        self._data: dict[tuple[Any, ...], Any] = {}
        self._lock = threading.RLock()

    def get(self, key: tuple[Any, ...], factory: Callable[[], T]) -> T:
        """Return the value stored at ``key``, creating it with ``factory`` on first use."""
        with self._lock:
            if key not in self._data:
                self._data[key] = factory()
            value: T = self._data[key]
            return value

    def stats(self, *key: Any) -> RunningStats:
        """Return the :class:`RunningStats` stored under ``("stats", *key)``."""
        return self.get(("stats", *key), RunningStats)

    def budget_bytes(self, fraction: float) -> int:
        """Bytes of the session memory budget granted to a store taking ``fraction`` of it."""
        budget_mb = self.get(("memory_budget_mb",), lambda: 200.0)
        return int(float(budget_mb) * 1024 * 1024 * fraction)

    def keys(self) -> list[tuple[Any, ...]]:
        """Return all stored keys."""
        with self._lock:
            return list(self._data)

    def clear(self) -> None:
        """Drop all state."""
        with self._lock:
            self._data.clear()
