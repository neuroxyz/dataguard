"""split_drift check: BGR, unnormalized or rescaled validation data, token and label drift."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, batched, codes, natural_images, normalize, run_splits

r = np.random.default_rng(0)
RAW_T, RAW_V = natural_images(320, seed=6), natural_images(256, seed=7)
YT, YV = r.integers(0, 10, 320), r.integers(0, 10, 256)


def flip(x: np.ndarray, seed: int) -> np.ndarray:
    pick = np.random.default_rng(seed).random(len(x)) < 0.5
    out = x.copy()
    out[pick] = out[pick][..., ::-1]
    return out


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_matched_pipelines_with_train_augmentation_are_clean(framework: str) -> None:
    sess = run_splits(
        framework, lambda e: batched(normalize(flip(RAW_T, e)), YT), batched(normalize(RAW_V), YV)
    )
    assert codes(sess, "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("normalized", [True, False])
def test_val_bgr(framework: str, normalized: bool) -> None:
    prep = normalize if normalized else (lambda x: x)
    val = np.ascontiguousarray(RAW_V[:, ::-1])
    sess = run_splits(framework, batched(prep(RAW_T), YT), batched(prep(val), YV))
    assert ("split_drift", "channel_order") in codes(sess, "warning")
    f = next(f for f in sess.findings if f.code == "channel_order")
    assert f.severity == "error" and "RGB vs BGR" in f.explanation


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_val_unnormalized(framework: str) -> None:
    sess = run_splits(framework, batched(normalize(RAW_T), YT), batched(RAW_V, YV))
    assert ("split_drift", "normalization_differs") in codes(sess, "warning")


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_val_in_0_255(framework: str) -> None:
    sess = run_splits(framework, batched(normalize(RAW_T), YT), batched(RAW_V * 255, YV))
    assert ("split_drift", "value_range") in codes(sess, "warning")


def test_token_length_and_pad_side() -> None:
    def toks(n: int, lo: int, hi: int, side: str, seed: int) -> list[dict]:
        g = np.random.default_rng(seed)
        ids = g.integers(5, 900, (n, 32))
        lengths = g.integers(lo, hi, n)
        real = np.arange(32)[None, :] < lengths[:, None]
        if side == "left":
            real = real[:, ::-1]
        ids = np.where(real, ids, 0)
        y = g.integers(0, 3, n)
        return [
            {
                "input_ids": ids[i : i + 32],
                "attention_mask": real[i : i + 32] * 1,
                "labels": y[i : i + 32],
            }
            for i in range(0, n, 32)
        ]

    clean = run_splits(
        "numpy", toks(320, 8, 30, "right", 1), toks(256, 8, 30, "right", 2), pad_id=0
    )
    assert codes(clean, "warning") == set()
    short = run_splits(
        "numpy", toks(320, 20, 30, "right", 1), toks(256, 4, 10, "right", 2), pad_id=0
    )
    assert ("split_drift", "token_length") in codes(short, "warning")
    side = run_splits("numpy", toks(320, 8, 30, "right", 1), toks(256, 8, 30, "left", 2), pad_id=0)
    assert ("split_drift", "pad_side") in codes(side, "warning")


def test_unseen_val_classes_is_info() -> None:
    x = r.normal(size=(1280, 8)).astype(np.float32)
    sess = run_splits(
        "numpy", batched(x, r.integers(0, 5, 1280), 64), batched(x[:256], r.integers(0, 7, 256), 64)
    )
    found = {f.code: f for f in sess.findings if f.check_id == "split_drift"}
    assert "unseen_classes" in found and found["unseen_classes"].severity == "info"
    assert found["unseen_classes"].evidence["unseen_classes"] == [5, 6]
