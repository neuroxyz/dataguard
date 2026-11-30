"""Fingerprint stores stay within the session memory budget under long streams."""

from __future__ import annotations

import tracemalloc

import numpy as np

import dataguard as dg
from dataguard.core.batchview import BatchView, Leaf


def test_streaming_500k_fingerprints_stays_under_budget() -> None:
    budget_mb = 20
    sess = dg.Session(
        mode="silent",
        async_=False,
        memory_budget_mb=budget_mb,
        summary_on_exit=False,
        disable=["label_learnability", "split_drift", "normalization"],
    )
    rng = np.random.default_rng(0)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    step = 0
    for split in ("train", "val"):
        for _ in range(250):  # 250 batches x 1000 rows = 250k fingerprints per split
            rows = rng.integers(0, 2**31, (1000, 4)).astype(np.int64)
            view = BatchView(
                [
                    Leaf("x", rows.astype(np.float32), role="tabular"),
                    Leaf("y", rng.integers(0, 5, 1000), role="label"),
                ],
                split=split,
                step=step,
                batch_size=1000,
            )
            sess.inspect(view)
            step += 1
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    used_mb = (peak - base) / 2**20
    assert used_mb < budget_mb, f"used {used_mb:.1f} MB"
    overlap = sess.state.get(("overlap", "x"), dict)
    assert len(overlap["train"].exact) < 250_000  # bounded, reservoir replaced the rest
    assert overlap["train"].exact.seen == 250_000
