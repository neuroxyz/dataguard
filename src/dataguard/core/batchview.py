"""Framework-neutral view of a batch: named leaves, their roles and numpy arrays.

Adapters convert framework tensors to numpy before building a view, so nothing here imports a
framework. Leaf names are dotted paths into the original batch structure, e.g. ``"0"``,
``"image"`` or ``"inputs.attention_mask"``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SPLITS = ("train", "val", "test")


@dataclass
class Leaf:
    """One array in a batch.

    Attributes:
        name: Dotted path of the leaf inside the batch structure.
        array: The (possibly subsampled) values as a numpy array.
        role: Semantic role such as ``"image"`` or ``"label"``; see :mod:`dataguard.core.spec`.
        framework: Framework the original value came from (``"torch"``, ``"tf"``, ``"jax"``,
            ``"numpy"``).
        layout: ``"NCHW"`` or ``"NHWC"`` for images with a channel axis, otherwise ``None``.
    """

    name: str
    array: np.ndarray[Any, Any]
    role: str = "ignore"
    framework: str = "numpy"
    layout: str | None = None

    @property
    def is_float(self) -> bool:
        """Whether the leaf holds floating-point values."""
        return bool(np.issubdtype(self.array.dtype, np.floating))

    @property
    def is_integer(self) -> bool:
        """Whether the leaf holds integer or boolean values."""
        return bool(np.issubdtype(self.array.dtype, np.integer) or self.array.dtype == np.bool_)

    @property
    def channel_axis(self) -> int | None:
        """Index of the channel axis for 4-D images, or ``None``."""
        if self.layout == "NCHW":
            return 1
        if self.layout == "NHWC":
            return self.array.ndim - 1
        return None


@dataclass
class BatchView:
    """Inspection-time view of a single batch.

    Attributes:
        leaves: Leaves of the batch, in flattening order.
        batch_index: Position of the batch within the current epoch or pass.
        split: ``"train"``, ``"val"`` or ``"test"``.
        step: Cumulative batch counter of the watcher that produced this view.
        epoch: Number of completed iterations over the loader before this batch. For validation
            and test watchers this counts evaluation passes.
        framework: Framework of the wrapped loader.
        batch_size: Number of items in the original batch, before subsampling.
        item_indices: Positions in the original batch of the items kept in ``leaves``.
        meta: Watcher options such as ``num_classes``, ``vocab_size`` or ``pad_id``.
    """

    leaves: list[Leaf]
    batch_index: int = 0
    split: str = "train"
    step: int = 0
    epoch: int = 0
    framework: str = "numpy"
    batch_size: int = 0
    item_indices: np.ndarray[Any, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_index(self) -> int:
        """Evaluation pass number; an alias of ``epoch`` that reads better for val/test."""
        return self.epoch

    def by_role(self, role: str) -> list[Leaf]:
        """Return all leaves with the given role."""
        return [leaf for leaf in self.leaves if leaf.role == role]

    def images(self) -> list[Leaf]:
        """Return image leaves."""
        return self.by_role("image")

    def tokens(self) -> list[Leaf]:
        """Return token-id leaves."""
        return self.by_role("tokens")

    def masks(self) -> list[Leaf]:
        """Return attention or padding mask leaves."""
        return self.by_role("mask")

    def labels(self) -> list[Leaf]:
        """Return label leaves."""
        return self.by_role("label")

    def tabular(self) -> list[Leaf]:
        """Return tabular feature leaves."""
        return self.by_role("tabular")

    def leaf(self, name: str) -> Leaf | None:
        """Return the leaf with the given path, or ``None``."""
        for leaf in self.leaves:
            if leaf.name == name:
                return leaf
        return None

    def primary_input(self) -> Leaf | None:
        """Return the main input leaf: the first image, else tokens, else tabular leaf."""
        for role in ("image", "tokens", "tabular"):
            found = self.by_role(role)
            if found:
                return found[0]
        return None

    @property
    def num_items(self) -> int:
        """Number of items kept in this view after subsampling."""
        for leaf in self.leaves:
            if leaf.array.ndim > 0:
                return int(leaf.array.shape[0])
        return 0


def _is_namedtuple(obj: object) -> bool:
    return isinstance(obj, tuple) and hasattr(obj, "_fields")


def _join(prefix: str, key: object) -> str:
    return f"{prefix}.{key}" if prefix else str(key)


def flatten_batch(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten a nested batch into ``(path, leaf)`` pairs.

    Tuples and lists are indexed by position, mappings by key, namedtuples and dataclass
    instances by field name. Anything else is a leaf. ``None`` values are dropped because they
    carry no data.

    Args:
        obj: The batch, any nesting of tuples, lists, dicts, namedtuples and dataclasses.
        prefix: Path prefix for recursive calls; leave empty.

    Returns:
        Leaves in depth-first order. A batch that is itself a leaf gets the path ``"batch"``.
    """
    if obj is None:
        return []
    if _is_namedtuple(obj):
        out: list[tuple[str, Any]] = []
        for name in obj._fields:
            out.extend(flatten_batch(getattr(obj, name), _join(prefix, name)))
        return out
    if isinstance(obj, (tuple, list)):
        out = []
        for i, item in enumerate(obj):
            out.extend(flatten_batch(item, _join(prefix, i)))
        return out
    if isinstance(obj, Mapping):
        out = []
        for key, value in obj.items():
            out.extend(flatten_batch(value, _join(prefix, key)))
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = []
        for f in dataclasses.fields(obj):
            out.extend(flatten_batch(getattr(obj, f.name), _join(prefix, f.name)))
        return out
    return [(prefix or "batch", obj)]
