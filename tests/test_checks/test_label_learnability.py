"""label_learnability check: labels permuted once are caught by the probe."""

from __future__ import annotations

import numpy as np
import pytest

import dataguard as dg
from tests.helpers import FRAMEWORKS, batched, codes, natural_images, run_splits

r = np.random.default_rng(0)
W = r.normal(size=(20, 5))
X = r.normal(size=(2400, 20)).astype(np.float32)
Y = (X @ W).argmax(axis=1)
XV = r.normal(size=(64, 20)).astype(np.float32)
YV = (XV @ W).argmax(axis=1)


def session() -> dg.Session:
    return dg.Session(
        mode="silent",
        async_=False,
        summary_on_exit=False,
        full_first=10_000,
        checks={"label_learnability": {"every_batches": 10}},
    )


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_learnable_labels_are_clean(framework: str) -> None:
    sess = run_splits(framework, batched(X, Y, 64), batched(XV, YV), epochs=1, session=session())
    assert codes(sess, "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_labels_permuted_once(framework: str) -> None:
    y_bad = np.random.default_rng(1).permutation(Y)
    sess = run_splits(
        framework, batched(X, y_bad, 64), batched(XV, YV), epochs=1, session=session()
    )
    assert codes(sess, "warning") == {("label_learnability", "labels_unlearnable")}
    f = sess.findings[0]
    assert f.confidence <= 0.6 and f.evidence["items"] >= 2000
    assert "not as proof" in f.explanation


def test_images_and_text() -> None:
    x = natural_images(2400, size=8, seed=5)
    m = x.mean(axis=(2, 3))
    y = (m - m.mean(axis=0)).argmax(axis=1)  # relatively dominant color: balanced, learnable
    sess = run_splits(
        "numpy", batched(x, y, 64), batched(x[:64], y[:64]), epochs=1, session=session()
    )
    assert ("label_learnability", "labels_unlearnable") not in codes(sess, "warning")
    ids = r.integers(5, 2000, (2400, 12))
    yt = (ids[:, 0] % 3).astype(np.int64)
    ids[:, 1] = 1000 + yt  # a token that reveals the class
    text = [
        {
            "input_ids": ids[i : i + 64],
            "labels": np.random.default_rng(2).permutation(yt)[i : i + 64],
        }
        for i in range(0, 2400, 64)
    ]
    val = [{"input_ids": ids[:64] + 3000, "labels": yt[:64]}]
    sess = run_splits("numpy", text, val, epochs=1, session=session())
    assert ("label_learnability", "labels_unlearnable") in codes(sess, "warning")
