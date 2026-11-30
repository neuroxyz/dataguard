"""split_overlap check: exact and near duplicates across splits, all frameworks."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, batched, codes, natural_images, normalize, run_splits

rng = np.random.default_rng(0)


def image_sets(overlap: float = 0.0, noise: float = 0.0, n_train: int = 320, n_val: int = 160):
    train_x = normalize(natural_images(n_train, seed=1))
    val_x = normalize(natural_images(n_val, seed=2))
    k = int(overlap * n_val)
    if k:
        picked = rng.choice(n_train, k, replace=False)
        copies = train_x[picked].copy()
        if noise:
            copies = copies + rng.normal(0, noise, copies.shape).astype(np.float32)
        val_x[:k] = copies
    y_tr, y_va = rng.integers(0, 10, n_train), rng.integers(0, 10, n_val)
    return batched(train_x, y_tr), batched(val_x, y_va)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_clean_splits(framework: str) -> None:
    train, val = image_sets()
    assert codes(run_splits(framework, train, val), "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_exact_overlap(framework: str) -> None:
    train, val = image_sets(overlap=0.1)
    sess = run_splits(framework, train, val)
    assert codes(sess, "warning") == {("split_overlap", "exact_overlap")}
    f = sess.findings[0]
    assert f.severity == "error" and f.evidence["matches"] == 16
    assert f.evidence["ci95_low"] <= 0.1 <= f.evidence["ci95_high"]
    assert "of val items also appear in training" in f.explanation


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_near_duplicates(framework: str) -> None:
    train, val = image_sets(overlap=0.1, noise=0.05)
    sess = run_splits(framework, train, val)
    assert codes(sess, "warning") == {("split_overlap", "near_duplicate")}
    f = sess.findings[0]
    assert f.evidence["near_matches"] >= 12 and 1 <= len(f.evidence["examples"]) <= 5
    # Each validation item is counted once, whichever side found the match.
    assert f.evidence["near_matches"] <= 16 <= f.evidence["val_items_checked"]


def test_text_exact_and_near_overlap() -> None:
    def seqs(n: int, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        out = np.zeros((n, 40), np.int64)
        for i, length in enumerate(r.integers(20, 40, n)):
            out[i, :length] = r.integers(5, 5000, length)
        return out

    tr, va = seqs(256, 1), seqs(128, 2)
    va[:13] = tr[:13]
    va[13:26] = tr[13:26]
    last = (va[13:26] != 0).sum(1) - 1
    va[np.arange(13, 26), last] = 7  # final token changed: near duplicate
    y = np.zeros(256, np.int64)

    def as_dicts(x: np.ndarray) -> list[dict]:
        return [
            {
                "input_ids": x[i : i + 32],
                "attention_mask": (x[i : i + 32] != 0) * 1,
                "labels": y[: len(x[i : i + 32])],
            }
            for i in range(0, len(x), 32)
        ]

    sess = run_splits("numpy", as_dicts(tr), as_dicts(va), pad_id=0)
    assert {("split_overlap", "exact_overlap"), ("split_overlap", "near_duplicate")} <= codes(
        sess, "warning"
    )


def test_tabular_exact_rows() -> None:
    x_tr = rng.normal(size=(256, 20)).astype(np.float32)
    x_va = rng.normal(size=(128, 20)).astype(np.float32)
    x_va[:20] = x_tr[:20]
    y = rng.integers(0, 5, 256)
    sess = run_splits("numpy", batched(x_tr, y), batched(x_va, y[:128]))
    assert codes(sess, "warning") == {("split_overlap", "exact_overlap")}
