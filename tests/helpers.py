"""Helpers to push the same numpy batches through each framework's wrapper."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

import dataguard as dg
from dataguard.checks import base as check_base
from dataguard.checks.base import Check
from dataguard.core.batchview import BatchView
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FRAMEWORKS = [
    pytest.param("torch", marks=pytest.mark.torch),
    pytest.param("tf", marks=pytest.mark.tf),
    pytest.param("jax", marks=pytest.mark.jax),
]


def tree_map(fn: Callable[[Any], Any], tree: Any) -> Any:
    if isinstance(tree, dict):
        return {k: tree_map(fn, v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(tree_map(fn, v) for v in tree)
    return fn(tree)


def make_loader(framework: str, batches: list[Any]) -> Any:
    """Build a loader of the framework's native kind yielding ``batches`` in order."""
    if framework == "torch":
        import torch
        from torch.utils.data import DataLoader, Dataset

        class Prebatched(Dataset):
            def __len__(self) -> int:
                return len(batches)

            def __getitem__(self, i: int) -> Any:
                return tree_map(torch.as_tensor, batches[i])

        return DataLoader(Prebatched(), batch_size=None, shuffle=False)
    if framework == "tf":
        import tensorflow as tf

        signature = tree_map(
            lambda a: tf.TensorSpec(shape=(None,) * a.ndim, dtype=tf.as_dtype(a.dtype)),
            batches[0],
        )

        def gen() -> Iterator[Any]:
            yield from batches

        return tf.data.Dataset.from_generator(gen, output_signature=signature)
    if framework == "jax":
        import jax.numpy as jnp

        return [tree_map(jnp.asarray, b) for b in batches]
    return list(batches)


def run(
    framework: str,
    batches: list[Any],
    role: str = "train",
    session: dg.Session | None = None,
    passes: int = 1,
    **watch_kwargs: Any,
) -> dg.Session:
    """Iterate ``batches`` through a watched loader ``passes`` times and return the session."""
    sess = session or dg.Session(mode="silent", async_=False, summary_on_exit=False)
    loader = dg.watch(make_loader(framework, batches), role=role, session=sess, **watch_kwargs)
    for _ in range(passes):
        for _ in loader:
            pass
    return sess


def codes(session: dg.Session, min_severity: str = "info") -> set[tuple[str, str]]:
    """Return ``(check_id, code)`` of findings at or above ``min_severity``."""
    rank = {"info": 0, "warning": 1, "error": 2}[min_severity]
    return {(f.check_id, f.code) for f in session.findings if f.rank >= rank}


class RaisingCheck(Check):
    id = "test_raising"

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        raise RuntimeError("deliberate failure")


@contextmanager
def raising_check() -> Iterator[None]:
    check_base.register_check(RaisingCheck)
    try:
        yield
    finally:
        check_base._REGISTRY.pop(RaisingCheck.id, None)


def image_batches(n: int = 4, layout: str = "NCHW", seed: int = 0) -> list[tuple]:
    rng = np.random.default_rng(seed)
    shape = (8, 3, 16, 16) if layout == "NCHW" else (8, 16, 16, 3)
    return [(rng.normal(0, 1, shape).astype(np.float32), rng.integers(0, 10, 8)) for _ in range(n)]


def text_batches(n: int = 4, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ids = rng.integers(5, 1000, (8, 12))
        lengths = rng.integers(4, 13, 8)
        mask = (np.arange(12)[None, :] < lengths[:, None]).astype(np.int64)
        out.append(
            {"input_ids": ids * mask, "attention_mask": mask, "labels": rng.integers(0, 4, 8)}
        )
    return out


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def natural_images(n: int, size: int = 16, seed: int = 0, layout: str = "NCHW") -> np.ndarray:
    """Smooth RGB images in [0, 1] whose channel statistics resemble natural photos."""
    rng = np.random.default_rng(seed)
    # Shared luminance plus channel-specific color noise (green tracks luminance most closely,
    # blue least), which gives the unequal channel correlations of real photos.
    chroma = np.array([0.35, 0.15, 0.6]).reshape(1, 3, 1, 1)
    blocks = rng.normal(0, 1, (n, 1, 4, 4)) + chroma * rng.normal(0, 1, (n, 3, 4, 4))
    img = np.kron(blocks, np.ones((1, 1, size // 4, size // 4)))
    img = img + 0.1 * rng.normal(0, 1, img.shape)
    img = IMAGENET_MEAN[None, :, None, None] + 0.2 * img
    img = np.clip(img, 0, 1).astype(np.float32)
    return img if layout == "NCHW" else np.ascontiguousarray(np.moveaxis(img, 1, -1))


def normalize(img: np.ndarray, layout: str = "NCHW") -> np.ndarray:
    shape = (1, 3, 1, 1) if layout == "NCHW" else (1, 1, 1, 3)
    return ((img - IMAGENET_MEAN.reshape(shape)) / IMAGENET_STD.reshape(shape)).astype(np.float32)


def labeled(images: list[np.ndarray], seed: int = 0, num_classes: int = 10) -> list[tuple]:
    rng = np.random.default_rng(seed)
    return [(x, rng.integers(0, num_classes, len(x))) for x in images]


def clean_image_batches(n: int = 6, seed: int = 0, layout: str = "NCHW") -> list[tuple]:
    return labeled(
        [normalize(natural_images(16, seed=seed + i, layout=layout), layout) for i in range(n)],
        seed,
    )


def token_batch(
    bs: int = 16,
    width: int = 24,
    pad_id: int = 0,
    side: str = "right",
    seed: int = 0,
    vocab: int = 1000,
    bos_id: int | None = None,
    mask: str = "ok",
) -> dict:
    """A tokenized batch with realistic variable lengths and a chosen mask bug."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(width // 3, width - 2, bs)
    ids = rng.integers(5, vocab, (bs, width))
    if bos_id is not None:
        ids[:, 0] = bos_id
    real = np.arange(width)[None, :] < lengths[:, None]
    if side == "left":
        real = real[:, ::-1]
        if bos_id is not None:
            ids[np.arange(bs), width - lengths] = bos_id
    elif side == "mixed":
        flip = rng.random(bs) < 0.5
        real[flip] = real[flip, ::-1]
    ids = np.where(real, ids, pad_id)
    m = real.astype(np.int64)
    if mask == "inverted":
        m = 1 - m
    elif mask == "ones":
        m = np.ones_like(m)
    return {"input_ids": ids, "attention_mask": m, "labels": rng.integers(0, 4, bs)}


def token_batches(n: int = 6, **kw: Any) -> list[dict]:
    return [token_batch(seed=i, **kw) for i in range(n)]


def run_splits(
    framework: str,
    train: list[Any],
    val: list[Any],
    epochs: int = 2,
    session: dg.Session | None = None,
    train_kwargs: dict[str, Any] | None = None,
    val_kwargs: dict[str, Any] | None = None,
    **watch_kwargs: Any,
) -> dg.Session:
    """Alternate full train epochs and validation passes, like a real training loop.

    ``train`` and ``val`` are lists of batches, or callables ``epoch -> batches`` for
    pipelines whose content changes per epoch (augmentation, reshuffled labels).
    """
    sess = session or dg.Session(mode="silent", async_=False, summary_on_exit=False)
    tr_batches = train if callable(train) else (lambda e: train)
    va_batches = val if callable(val) else (lambda e: val)
    if framework == "torch" or framework == "numpy" or framework == "jax":
        # Epoch-dependent content needs a loader that re-reads the source on every iter().
        class Source:
            def __init__(self, fn: Callable[[int], list[Any]]) -> None:
                self.fn, self.epoch = fn, -1

            def __iter__(self) -> Iterator[Any]:
                self.epoch += 1
                return iter(self.fn(self.epoch))

        tr_src, va_src = Source(tr_batches), Source(va_batches)
        conv = _converter(framework)
        tr_loader = dg.watch(
            _mapped(tr_src, conv),
            role="train",
            session=sess,
            **{**watch_kwargs, **(train_kwargs or {})},
        )
        va_loader = dg.watch(
            _mapped(va_src, conv),
            role="val",
            session=sess,
            **{**watch_kwargs, **(val_kwargs or {})},
        )
    else:
        import tensorflow as tf

        state = {"train": -1, "val": -1}

        def ds_for(name: str, fn: Callable[[int], list[Any]]) -> Any:
            first = fn(0)[0]
            sig = tree_map(
                lambda a: tf.TensorSpec(shape=(None,) * a.ndim, dtype=tf.as_dtype(a.dtype)),
                first,
            )

            def gen() -> Iterator[Any]:
                state[name] += 1
                yield from fn(state[name])

            return tf.data.Dataset.from_generator(gen, output_signature=sig)

        tr_loader = dg.watch(
            ds_for("train", tr_batches),
            role="train",
            session=sess,
            **{**watch_kwargs, **(train_kwargs or {})},
        )
        va_loader = dg.watch(
            ds_for("val", va_batches),
            role="val",
            session=sess,
            **{**watch_kwargs, **(val_kwargs or {})},
        )
    for _ in range(epochs):
        for _ in tr_loader:
            pass
        for _ in va_loader:
            pass
    return sess


def _converter(framework: str) -> Callable[[Any], Any]:
    if framework == "torch":
        import torch

        return lambda b: tree_map(torch.as_tensor, b)
    if framework == "jax":
        import jax.numpy as jnp

        return lambda b: tree_map(jnp.asarray, b)
    return lambda b: b


class _mapped:
    """Re-iterable that converts each batch of a re-iterable source."""

    def __init__(self, source: Any, fn: Callable[[Any], Any]) -> None:
        self.source, self.fn = source, fn

    def __iter__(self) -> Iterator[Any]:
        return (self.fn(b) for b in self.source)


def batched(x: np.ndarray, y: np.ndarray, bs: int = 32) -> list[tuple]:
    return [(x[i : i + bs], y[i : i + bs]) for i in range(0, len(x), bs)]
