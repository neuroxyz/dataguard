"""Sampling policy that decides which batches are inspected and bounds the time spent.

Inspection must never slow training noticeably: after the first ``full_first`` batches only
every ``every``-th batch is inspected, at most ``max_items`` items of a batch are looked at,
and with ``async_=True`` checks run on one background thread behind a small bounded queue. A
full queue means the batch is skipped, never that training waits.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger("dataguard")


@dataclass
class SamplingPolicy:
    """How often and how much DataGuard inspects.

    Attributes:
        full_first: Inspect every one of the first ``full_first`` batches of a watcher.
        every: Afterwards inspect every ``every``-th batch.
        max_seconds_per_check: Time budget per check per batch; slower checks run less often.
        async_: Run checks on a background thread instead of the training thread.
        max_items: Maximum number of items inspected per batch.
        queue_size: Capacity of the background queue; extra batches are skipped.
        seed: Seed for choosing which items of a batch are inspected.
    """

    full_first: int = 50
    every: int = 20
    max_seconds_per_check: float = 0.05
    async_: bool = True
    max_items: int = 64
    queue_size: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        if self.every < 1:
            raise ValueError("every must be >= 1")
        if self.max_items < 1:
            raise ValueError("max_items must be >= 1")
        if self.queue_size < 1:
            raise ValueError("queue_size must be >= 1")


class Sampler:
    """Applies a :class:`SamplingPolicy` and runs inspections inline or in the background."""

    def __init__(self, policy: SamplingPolicy | None = None) -> None:
        self.policy = policy or SamplingPolicy()
        self.rng = np.random.default_rng(self.policy.seed)
        self.inspected = 0
        self.skipped = 0
        self.not_sampled = 0
        self.seconds = 0.0
        self._lock = threading.Lock()
        self._queue: queue.Queue[Callable[[], object] | None] | None = None
        self._worker: threading.Thread | None = None

    def should_inspect(self, step: int) -> bool:
        """Return whether the batch at ``step`` (0-based, per watcher) should be inspected."""
        p = self.policy
        if step < p.full_first or (step - p.full_first) % p.every == 0:
            return True
        with self._lock:
            self.not_sampled += 1
        return False

    def choose_items(self, batch_size: int, position: int | None = None) -> np.ndarray[Any, Any]:
        """Return sorted indices of at most ``max_items`` items to inspect from a batch.

        Args:
            batch_size: Items in the batch.
            position: When given, the choice depends only on the seed and this position, so
                repeated passes over the same data inspect the same items.
        """
        if batch_size <= self.policy.max_items:
            return np.arange(batch_size)
        if position is not None:
            rng = np.random.default_rng([self.policy.seed, position])
            return np.sort(rng.choice(batch_size, size=self.policy.max_items, replace=False))
        with self._lock:
            picked = self.rng.choice(batch_size, size=self.policy.max_items, replace=False)
        return np.sort(picked)

    def submit(self, task: Callable[[], object]) -> bool:
        """Run ``task`` now or queue it for the background worker.

        Args:
            task: The inspection to run. It must not raise; exceptions are logged and dropped.

        Returns:
            ``False`` if the background queue was full and the task was skipped.
        """
        if not self.policy.async_:
            self._run(task)
            return True
        q = self._ensure_worker()
        try:
            q.put_nowait(task)
        except queue.Full:
            with self._lock:
                self.skipped += 1
            return False
        return True

    def flush(self, timeout: float | None = 10.0) -> bool:
        """Wait until queued inspections finish.

        Args:
            timeout: Maximum seconds to wait, or ``None`` to wait indefinitely.

        Returns:
            ``True`` if the queue drained in time.
        """
        q = self._queue
        if q is None:
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        while q.unfinished_tasks:
            if deadline is not None and time.monotonic() > deadline:
                return False
            time.sleep(0.002)
        return True

    def close(self, timeout: float | None = 10.0) -> None:
        """Drain the queue and stop the background worker."""
        self.flush(timeout)
        q, worker = self._queue, self._worker
        if q is not None and worker is not None:
            with contextlib.suppress(queue.Full):
                q.put_nowait(None)
            worker.join(timeout=1.0)
        self._queue, self._worker = None, None

    def stats(self) -> dict[str, float]:
        """Return inspected, skipped and not-sampled counts and seconds spent inspecting."""
        with self._lock:
            return {
                "inspected": self.inspected,
                "skipped": self.skipped,
                "not_sampled": self.not_sampled,
                "seconds": round(self.seconds, 6),
            }

    def _ensure_worker(self) -> queue.Queue[Callable[[], object] | None]:
        with self._lock:
            if self._queue is None or self._worker is None or not self._worker.is_alive():
                self._queue = queue.Queue(maxsize=self.policy.queue_size)
                self._worker = threading.Thread(
                    target=self._loop, args=(self._queue,), name="dataguard-inspector", daemon=True
                )
                self._worker.start()
            return self._queue

    def _loop(self, q: queue.Queue[Callable[[], object] | None]) -> None:
        while True:
            task = q.get()
            try:
                if task is None:
                    return
                self._run(task)
            finally:
                q.task_done()

    def _run(self, task: Callable[[], object]) -> None:
        start = time.perf_counter()
        try:
            task()
        except Exception:  # The training loop must survive any inspection failure.
            logger.warning("DataGuard internal error during inspection", exc_info=True)
        finally:
            with self._lock:
                self.inspected += 1
                self.seconds += time.perf_counter() - start
