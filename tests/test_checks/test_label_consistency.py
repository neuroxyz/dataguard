"""label_consistency check: labels reshuffled every epoch, and mixup with soft labels."""

from __future__ import annotations

import numpy as np
import pytest

import dataguard as dg
from tests.helpers import FRAMEWORKS, batched, codes, natural_images, normalize, run_splits

r = np.random.default_rng(0)
X = normalize(natural_images(192, seed=3))
Y = r.integers(0, 10, 192)
XV, YV = normalize(natural_images(64, seed=4)), r.integers(0, 10, 64)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_stable_pairs_are_clean(framework: str) -> None:
    sess = run_splits(framework, batched(X, Y), batched(XV, YV), epochs=3)
    assert codes(sess, "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_labels_shuffled_per_epoch(framework: str) -> None:
    def train(epoch: int) -> list:
        return batched(X, np.random.default_rng(epoch).permutation(Y))

    sess = run_splits(framework, train, batched(XV, YV), epochs=2)
    assert codes(sess, "warning") == {("label_consistency", "label_changed")}
    f = sess.findings[0]
    assert f.severity == "error" and f.evidence["change_rate"] > 0.5
    assert "soft_labels=True" in f.explanation


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_mixup_with_soft_labels(framework: str) -> None:
    onehot = np.eye(10, dtype=np.float32)[Y]

    def mixup(epoch: int) -> list:
        lam = np.random.default_rng(epoch).uniform(0.6, 0.9)
        return batched(X, (lam * onehot + (1 - lam) * onehot[::-1]).astype(np.float32))

    sess = run_splits(
        framework, mixup, batched(XV, YV), epochs=2, train_kwargs={"soft_labels": True}
    )
    assert codes(sess, "warning") == set()


def test_shuffled_order_with_stable_pairs_is_clean() -> None:
    def train(epoch: int) -> list:
        p = np.random.default_rng(epoch).permutation(len(X))
        return batched(X[p], Y[p])

    sess = run_splits("numpy", train, batched(XV, YV), epochs=3)
    assert codes(sess, "warning") == set()


def test_text_inputs() -> None:
    ids = r.integers(5, 500, (128, 16))
    y = r.integers(0, 4, 128)

    def train(epoch: int) -> list:
        yy = np.random.default_rng(epoch).permutation(y)
        return [{"input_ids": ids[i : i + 32], "labels": yy[i : i + 32]} for i in range(0, 128, 32)]

    sess = dg.Session(mode="silent", async_=False, summary_on_exit=False)
    run_splits("numpy", train, [{"input_ids": ids[:8], "labels": y[:8]}], session=sess)
    assert ("label_consistency", "label_changed") in codes(sess, "warning")
