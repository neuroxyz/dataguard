"""val_augmentation check: random flips/crops on validation, with native framework ops."""

from __future__ import annotations

import numpy as np
import pytest

import dataguard as dg
from tests.helpers import FRAMEWORKS, batched, codes, natural_images, normalize, run_splits

N_TRAIN, N_VAL = 128, 96


def data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.random.default_rng(0)
    return (
        normalize(natural_images(N_TRAIN, seed=1)),
        r.integers(0, 10, N_TRAIN),
        normalize(natural_images(N_VAL, seed=2)),
        r.integers(0, 10, N_VAL),
    )


def flip(x: np.ndarray, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    out = x.copy()
    pick = r.random(len(x)) < 0.5
    out[pick] = out[pick][..., ::-1]
    return out


def crop(x: np.ndarray, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    padded = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="reflect")
    out = np.empty_like(x)
    for i in range(len(x)):
        dy, dx = r.integers(0, 5, 2)
        out[i] = padded[i, :, dy : dy + x.shape[2], dx : dx + x.shape[3]]
    return out


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_train_only_augmentation_is_clean(framework: str) -> None:
    xt, yt, xv, yv = data()
    sess = run_splits(framework, lambda e: batched(flip(xt, e), yt), batched(xv, yv), epochs=3)
    assert codes(sess, "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(("aug", "kind"), [(flip, "random flip"), (crop, "random crop")])
def test_random_val_transform(framework: str, aug, kind: str) -> None:  # type: ignore[no-untyped-def]
    xt, yt, xv, yv = data()
    sess = run_splits(framework, batched(xt, yt), lambda e: batched(aug(xv, 100 + e), yv), epochs=2)
    assert ("val_augmentation", "random_val_transform") in codes(sess, "warning")
    f = next(f for f in sess.findings if f.check_id == "val_augmentation")
    assert kind in f.explanation and f.split == "val"


def test_needs_two_passes() -> None:
    xt, yt, xv, yv = data()
    sess = run_splits("numpy", batched(xt, yt), lambda e: batched(flip(xv, e), yv), epochs=1)
    assert codes(sess) == set()


def _native_session() -> dg.Session:
    return dg.Session(mode="silent", async_=False, summary_on_exit=False)


@pytest.mark.torch
def test_torch_random_horizontal_flip_on_val() -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    _, _, xv, yv = data()

    class Val(Dataset):
        def __len__(self) -> int:
            return len(xv)

        def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
            x = torch.as_tensor(xv[i])
            if torch.rand(()) < 0.5:  # what transforms.RandomHorizontalFlip does
                x = torch.flip(x, dims=[-1])
            return x, int(yv[i])

    sess = _native_session()
    loader = dg.watch(DataLoader(Val(), batch_size=32), role="val", session=sess)
    for _ in range(2):
        list(loader)
    assert ("val_augmentation", "random_val_transform") in codes(sess, "warning")


@pytest.mark.tf
def test_tf_random_flip_on_val() -> None:
    import tensorflow as tf

    _, _, xv, yv = data()
    nhwc = np.ascontiguousarray(np.moveaxis(xv, 1, -1))
    ds = (
        tf.data.Dataset.from_tensor_slices((nhwc, yv))
        .map(lambda x, y: (tf.image.random_flip_left_right(x), y))
        .batch(32)
    )
    sess = _native_session()
    loader = dg.watch(ds, role="val", session=sess)
    for _ in range(2):
        list(loader)
    assert ("val_augmentation", "random_val_transform") in codes(sess, "warning")


@pytest.mark.jax
def test_jax_random_flip_on_val() -> None:
    import jax
    import jax.numpy as jnp

    _, _, xv, yv = data()

    class Val:
        def __init__(self) -> None:
            self.key = jax.random.PRNGKey(0)

        def __iter__(self):  # type: ignore[no-untyped-def]
            for i in range(0, len(xv), 32):
                self.key, sub = jax.random.split(self.key)
                x = jnp.asarray(xv[i : i + 32])
                pick = jax.random.bernoulli(sub, 0.5, (len(x), 1, 1, 1))
                yield jnp.where(pick, x[..., ::-1], x), jnp.asarray(yv[i : i + 32])

    sess = _native_session()
    loader = dg.watch(Val(), role="val", session=sess)
    for _ in range(2):
        list(loader)
    assert ("val_augmentation", "random_val_transform") in codes(sess, "warning")
