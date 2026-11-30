"""The numpy adapter and the generic iterable wrapper without any framework."""

from __future__ import annotations

import numpy as np

import dataguard as dg
from dataguard.adapters import adapt, library_of, select_rows


class ArrayLike:
    def __array__(self, dtype=None, copy=None):  # type: ignore[no-untyped-def]
        return np.arange(6).reshape(3, 2)


def test_numpy_adapter_converts_and_skips() -> None:
    batch = {
        "x": np.arange(12.0).reshape(6, 2),
        "like": ArrayLike(),
        "names": np.array(["a"] * 6),
        "text": "hello",
        "scalar": 3,
        "obj": object(),
    }
    out = adapt(batch, lambda n: np.array([0, 5]))
    leaves = dict(out.leaves)
    assert out.batch_size == 6 and set(leaves) == {"x", "like"}
    assert leaves["x"].tolist() == [[0.0, 1.0], [10.0, 11.0]]
    assert leaves["like"].shape == (3, 2)  # not batched like "x", kept whole


def test_library_of_and_select_rows() -> None:
    assert library_of(np.zeros(1)) == "numpy" and library_of(1) == "numpy"
    arr = np.arange(4)
    assert select_rows(arr, np.arange(4), 4) is arr
    assert select_rows(arr, np.array([1]), 4).tolist() == [1]


def test_unbatched_scalars_give_zero_batch_size() -> None:
    out = adapt({"lr": 0.1}, lambda n: np.arange(n))
    assert out.batch_size == 0 and out.leaves == []


def test_watch_plain_numpy_iterator_and_adapter_failure() -> None:
    sess = dg.Session(mode="warn", async_=False, summary_on_exit=False)
    data = [(np.zeros((2, 3), np.float32), np.zeros(2, np.int64))] * 3
    w = dg.watch(iter(data), session=sess)
    assert [b is d for b, d in zip(w, data, strict=True)] == [True] * 3

    def broken(batch, choose):  # type: ignore[no-untyped-def]
        raise RuntimeError("adapter bug")

    w2 = dg.watch(data, session=sess)
    w2.watcher.adapter = broken
    assert sum(1 for _ in w2) == 3 and w2.watcher.disabled
