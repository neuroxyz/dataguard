"""Exact hashes, perceptual hashes, MinHash and the bounded stores."""

from __future__ import annotations

import numpy as np
import pytest

from dataguard.core.fingerprint import (
    FingerprintStore,
    MinHashIndex,
    PhashIndex,
    downsample,
    exact_hash,
    hamming,
    image_phash,
    minhash_similarity,
    popcount,
    strip_pad,
    thumbnail,
    to_gray,
    token_minhash,
)

rng = np.random.default_rng(0)


def smooth_image(seed: int, layout: str = "NCHW") -> np.ndarray:
    r = np.random.default_rng(seed)
    base = r.random((3, 4, 4)).astype(np.float32)
    img = np.kron(base, np.ones((1, 8, 8), np.float32))  # 3x32x32 with real structure
    return img if layout == "NCHW" else np.moveaxis(img, 0, -1)


def test_exact_hash_identity_and_sensitivity() -> None:
    a = rng.random((3, 8, 8)).astype(np.float32)
    assert exact_hash(a) == exact_hash(a.copy())
    b = a.copy()
    b[0, 0, 0] += 1e-3
    assert exact_hash(a) != exact_hash(b)
    assert exact_hash(a) != exact_hash(a.astype(np.float64))
    assert exact_hash(np.zeros(4)) != exact_hash(np.zeros((2, 2)))
    assert exact_hash(a[:, ::2]) == exact_hash(np.ascontiguousarray(a[:, ::2]))


def test_phash_identical_and_noise_tolerant() -> None:
    img = smooth_image(1)
    assert image_phash(img, "NCHW") == image_phash(img.copy(), "NCHW")
    noisy = img + rng.normal(0, 0.02, img.shape).astype(np.float32)
    assert hamming(image_phash(img, "NCHW"), image_phash(noisy, "NCHW")) <= 4
    other = smooth_image(2)
    assert hamming(image_phash(img, "NCHW"), image_phash(other, "NCHW")) > 10


def test_phash_layouts_and_flip() -> None:
    nchw, nhwc = smooth_image(3), smooth_image(3, "NHWC")
    assert image_phash(nchw, "NCHW") == image_phash(nhwc, "NHWC")
    assert image_phash(nchw, None) == image_phash(nchw, "NCHW")
    flipped = nchw[:, :, ::-1].copy()
    assert image_phash(flipped, "NCHW", flip=True) == image_phash(nchw, "NCHW")
    gray = rng.random((5, 5)).astype(np.float32)  # smaller than 8x8 is upsampled
    assert isinstance(image_phash(gray), int)
    assert image_phash(np.full((8, 8), 0.5)) == 0
    assert to_gray(nhwc, "NHWC").shape == (32, 32)


def test_downsample_shapes() -> None:
    assert downsample(smooth_image(4), "NCHW").shape == (3, 8, 8)
    assert downsample(smooth_image(4, "NHWC"), "NHWC").shape == (3, 8, 8)
    assert downsample(rng.random((28, 28)), None, size=4).shape == (1, 4, 4)
    np.testing.assert_allclose(downsample(np.ones((3, 16, 16)), "NCHW"), 1.0)


def test_popcount_and_hamming(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.array([0, 1, 3, 2**64 - 1], dtype=np.uint64)
    assert popcount(x).tolist() == [0, 1, 2, 64]
    monkeypatch.delattr(np, "bitwise_count", raising=False)  # numpy < 2.0 path
    assert popcount(x).tolist() == [0, 1, 2, 64]
    assert hamming(0b1011, 0b0001) == 2


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    ga = {tuple(a[i : i + 3]) for i in range(len(a) - 2)}
    gb = {tuple(b[i : i + 3]) for i in range(len(b) - 2)}
    return len(ga & gb) / len(ga | gb)


def test_minhash_tracks_jaccard() -> None:
    errors = []
    for trial in range(100):
        r = np.random.default_rng(trial)
        a = r.integers(5, 30000, 120)
        b = a.copy()
        n_change = int(r.integers(0, 60))
        pos = r.choice(120, n_change, replace=False)
        b[pos] = r.integers(5, 30000, n_change)
        est = minhash_similarity(token_minhash(a), token_minhash(b))
        errors.append(abs(est - _jaccard(a, b)))
    # With k=64 the estimate's standard deviation is at most 0.0625, so a few pairs may land
    # just outside 0.1; the estimator must be unbiased and within 0.1 for the vast majority.
    assert float(np.mean(errors)) < 0.06
    assert float(np.mean(np.array(errors) <= 0.1)) >= 0.9


def test_minhash_ignores_padding_and_short_sequences() -> None:
    ids = np.array([7, 8, 9, 10, 11])
    padded = np.concatenate([ids, np.zeros(20, dtype=ids.dtype)])
    assert (token_minhash(ids, pad_id=0) == token_minhash(padded, pad_id=0)).all()
    assert token_minhash(np.array([5, 6]), k=8).shape == (8,)
    empty = token_minhash(np.zeros(4, np.int64), k=4, pad_id=0)
    assert (empty == np.iinfo(np.uint64).max).all()
    assert strip_pad(padded, 0).tolist() == ids.tolist()
    assert strip_pad(ids, None) is not None


def test_fingerprint_store_lookup_and_bound() -> None:
    store = FingerprintStore(max_entries=100, seed=1)
    assert store.add(1, "train", step=3, index=2, epoch=0, value=2**64 - 5) is None
    prev = store.add(1, "val", step=9)
    assert prev is not None and prev.split == "train" and prev.step == 3 and prev.index == 2
    assert prev.value == 2**64 - 5
    assert store.lookup(1) == prev and 1 in store and store.lookup(2) is None
    for key in range(2, 5000):
        store.add(key, "train", step=key)
    assert len(store) == 100 and store.capacity == 100 and store.seen == 4999
    kept = [k for k in range(5000) if k in store]
    assert len(kept) == 100
    assert np.mean(kept) > 1000  # reservoir keeps late entries, not just the first 100
    assert store.nbytes() < 100 * 200
    with pytest.raises(ValueError):
        FingerprintStore(max_entries=0)


def test_phash_index_query() -> None:
    idx = PhashIndex(capacity=10)
    assert idx.query(0) == []
    idx.add(0b1111, "train", step=1, index=0)
    idx.add(0b0000, "train", step=2, index=1)
    idx.add(2**63, "train", step=3, index=2)
    hits = idx.query(0b0111, max_distance=3)
    assert [(d, r.step) for d, r in hits] == [(1, 1), (3, 2)]
    for i in range(100):
        idx.add(i, "val", step=i)
    assert len(idx) == 10 and idx.nbytes() > 0
    assert idx.thumbnail(0) is None and idx.record(0).split in ("train", "val")


def test_thumbnails_confirm_near_duplicates() -> None:
    idx = PhashIndex(capacity=4, thumbnails=True)
    img = smooth_image(5)
    idx.add(image_phash(img, "NCHW"), "train", step=1, thumb=thumbnail(img, "NCHW"))
    noisy = img + rng.normal(0, 0.02, img.shape).astype(np.float32)
    ((_dist, slot),) = idx.query_slots(image_phash(noisy, "NCHW"), max_distance=4)
    stored = idx.thumbnail(slot)
    assert stored is not None and stored.shape == (64,)
    close = np.abs(stored.astype(np.float32) - thumbnail(noisy, "NCHW")).mean()
    far = np.abs(stored.astype(np.float32) - thumbnail(smooth_image(6), "NCHW")).mean()
    assert close < 0.2 < far
    assert idx.nbytes() > 4 * 64 * 2


def test_minhash_index_finds_near_duplicates() -> None:
    idx = MinHashIndex(capacity=50, seed=0)
    base = rng.integers(5, 30000, 100)
    idx.add(token_minhash(base), "train", step=4, index=1)
    for i in range(20):
        idx.add(token_minhash(rng.integers(5, 30000, 100)), "train", step=10 + i)
    near = base.copy()
    near[50] = 3
    hit = idx.query(token_minhash(near), threshold=0.9)
    assert hit is not None and hit[1].step == 4 and hit[0] >= 0.9
    assert idx.query(token_minhash(rng.integers(5, 30000, 100))) is None
    for i in range(200):
        idx.add(token_minhash(rng.integers(5, 30000, 50)), "val", step=i)
    assert len(idx) == 50 and idx.nbytes() > 0
    with pytest.raises(ValueError):
        MinHashIndex(k=10, bands=3)
