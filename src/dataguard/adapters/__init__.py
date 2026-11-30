"""Convert framework batches to numpy leaves for inspection.

Each value is routed to the converter of the library that produced it (``torch``,
``tensorflow``, ``jax`` or numpy), so a JAX training loop fed by a PyTorch DataLoader still
works. Framework modules are imported only inside the converter that needs them, and only
when a value of that type shows up, so the library itself never imports a framework.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dataguard.core.batchview import flatten_batch

Chooser = Callable[[int], np.ndarray]


@dataclass
class Converted:
    """Result of converting one leaf.

    Attributes:
        arrays: ``(path_suffix, array)`` pairs; the suffix is ``""`` for the leaf itself and
            e.g. ``".mask"`` for derived leaves.
        note: Reason the leaf was skipped, if it was.
    """

    arrays: list[tuple[str, np.ndarray]] = field(default_factory=list)
    note: str | None = None


@dataclass
class AdaptedBatch:
    """A batch converted to numpy.

    Attributes:
        leaves: ``(path, array)`` pairs of the inspected items.
        batch_size: Items in the original batch.
        indices: Positions of the inspected items in the original batch.
        notes: ``(path, reason)`` for leaves that were skipped.
    """

    leaves: list[tuple[str, np.ndarray]]
    batch_size: int
    indices: np.ndarray
    notes: list[tuple[str, str]] = field(default_factory=list)


def library_of(value: Any) -> str:
    """Return ``"torch"``, ``"tf"``, ``"jax"`` or ``"numpy"`` for a leaf value."""
    root = type(value).__module__.split(".", 1)[0]
    if root == "torch":
        return "torch"
    if root in ("tensorflow", "keras", "tf_keras"):
        return "tf"
    if root in ("jax", "jaxlib"):
        return "jax"
    return "numpy"


def _converters() -> dict[str, Any]:
    from dataguard.adapters import jax as jax_adapter
    from dataguard.adapters import numpy as numpy_adapter
    from dataguard.adapters import tf as tf_adapter
    from dataguard.adapters import torch as torch_adapter

    return {
        "torch": torch_adapter,
        "tf": tf_adapter,
        "jax": jax_adapter,
        "numpy": numpy_adapter,
    }


def adapt(
    batch: Any,
    choose: Chooser,
    flatten: Callable[[Any], list[tuple[str, Any]]] = flatten_batch,
) -> AdaptedBatch:
    """Flatten ``batch``, choose items to inspect and convert those items to numpy.

    Only the chosen items are transferred to the host, so inspecting a batch never copies
    the whole batch off the accelerator.

    Args:
        batch: The batch exactly as the loader yielded it.
        choose: Given the batch size, returns indices of items to inspect.
        flatten: Function producing ``(path, value)`` leaves.

    Returns:
        The converted batch.
    """
    converters = _converters()
    pairs = [(path, converters[library_of(v)].unwrap(v)) for path, v in flatten(batch)]
    batch_size = 0
    for _, value in pairs:
        size = converters[library_of(value)].leading_dim(value)
        if size is not None:
            batch_size = size
            break
    indices = choose(batch_size)
    leaves: list[tuple[str, np.ndarray]] = []
    notes: list[tuple[str, str]] = []
    for path, value in pairs:
        result: Converted = converters[library_of(value)].convert(value, indices, batch_size)
        if result.note:
            notes.append((path, result.note))
        leaves.extend((path + suffix, arr) for suffix, arr in result.arrays)
    return AdaptedBatch(leaves, batch_size, indices, notes)


def select_rows(arr: np.ndarray, indices: np.ndarray, batch_size: int) -> np.ndarray:
    """Return ``arr[indices]`` when ``arr`` is batched, else ``arr`` itself."""
    if arr.ndim > 0 and arr.shape[0] == batch_size and len(indices) < batch_size:
        return np.asarray(arr[indices])
    return arr
