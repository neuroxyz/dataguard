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
