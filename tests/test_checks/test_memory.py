"""Fingerprint stores stay within the session memory budget under long streams."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

# Measured in a fresh interpreter: tracemalloc counts every thread, and background inspection
# threads left by other tests in this process would otherwise inflate the peak.
SCRIPT = textwrap.dedent(
    """
    import json, tracemalloc
    import numpy as np
    import dataguard as dg
    from dataguard.core.batchview import BatchView, Leaf

    budget_mb = 20
    sess = dg.Session(mode="silent", async_=False, memory_budget_mb=budget_mb,
                      summary_on_exit=False,
                      disable=["label_learnability", "split_drift", "normalization"])
    rng = np.random.default_rng(0)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    step = 0
    for split in ("train", "val"):
        for _ in range(250):  # 250 batches x 1000 rows = 250k fingerprints per split
            rows = rng.integers(0, 2**31, (1000, 4)).astype(np.float32)
            view = BatchView(
                [Leaf("x", rows, role="tabular"),
                 Leaf("y", rng.integers(0, 5, 1000), role="label")],
                split=split, step=step, batch_size=1000,
            )
            sess.inspect(view)
            step += 1
    peak = tracemalloc.get_traced_memory()[1]
    overlap = sess.state.get(("overlap", "x"), dict)
    print(json.dumps({"used_mb": (peak - base) / 2**20, "budget_mb": budget_mb,
                      "stored": len(overlap["train"].exact),
                      "seen": overlap["train"].exact.seen}))
    """
)


def test_streaming_500k_fingerprints_stays_under_budget() -> None:
    # pytest-cov would otherwise trace the subprocess, and its bookkeeping counts as memory.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COV_CORE", "COVERAGE"))}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        env=env,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["used_mb"] < result["budget_mb"], result
    assert result["seen"] == 250_000
    assert result["stored"] < 250_000  # bounded: reservoir replacement kept a sample
