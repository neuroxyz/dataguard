"""Sampling decisions, item subsampling and non-blocking background inspection."""

from __future__ import annotations

import threading
import time

import pytest

from dataguard.core.sampler import Sampler, SamplingPolicy


def test_policy_validation() -> None:
    for bad in ({"every": 0}, {"max_items": 0}, {"queue_size": 0}):
        with pytest.raises(ValueError):
            SamplingPolicy(**bad)


def test_should_inspect_schedule() -> None:
    s = Sampler(SamplingPolicy(full_first=5, every=3))
    chosen = [step for step in range(20) if s.should_inspect(step)]
    assert chosen == [0, 1, 2, 3, 4, 5, 8, 11, 14, 17]
    assert s.stats()["not_sampled"] == 10


def test_choose_items_is_bounded_sorted_and_seeded() -> None:
    a = Sampler(SamplingPolicy(max_items=8, seed=1)).choose_items(100)
    b = Sampler(SamplingPolicy(max_items=8, seed=1)).choose_items(100)
    assert len(a) == 8 and list(a) == sorted(a) and (a == b).all()
    assert list(Sampler(SamplingPolicy(max_items=8)).choose_items(5)) == [0, 1, 2, 3, 4]
    s = Sampler(SamplingPolicy(max_items=8, seed=3))
    first, again = s.choose_items(100, position=4), s.choose_items(100, position=4)
    assert (first == again).all() and not (first == s.choose_items(100, position=5)).all()


def test_inline_mode_runs_immediately_and_swallows_errors() -> None:
    s = Sampler(SamplingPolicy(async_=False))
    ran = []
    assert s.submit(lambda: ran.append(1))

    def boom() -> None:
        raise RuntimeError("x")

    assert s.submit(boom)
    assert ran == [1] and s.stats()["inspected"] == 2
    assert s.flush() and s.close() is None


def test_slow_check_never_blocks_producer() -> None:
    s = Sampler(SamplingPolicy(async_=True, queue_size=4))
    release = threading.Event()
    started = []

    def slow() -> None:
        started.append(1)
        release.wait(5)

    t0 = time.perf_counter()
    accepted = [s.submit(slow) for _ in range(50)]
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, "submitting must not wait for slow inspections"
    assert sum(accepted) <= 5 and s.stats()["skipped"] >= 45
    release.set()
    assert s.flush(timeout=5)
    st = s.stats()
    assert st["inspected"] == sum(accepted) and st["seconds"] >= 0
    s.close()


def test_flush_times_out_and_worker_restarts() -> None:
    s = Sampler(SamplingPolicy(async_=True))
    gate = threading.Event()
    s.submit(lambda: gate.wait(5))
    assert not s.flush(timeout=0.05)
    gate.set()
    s.close()
    done = []
    s.submit(lambda: done.append(1))
    assert s.flush(timeout=5) and done == [1]
    s.close()
