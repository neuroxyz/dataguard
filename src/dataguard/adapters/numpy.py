"""Passthrough adapter for numpy arrays and other array-likes."""

from __future__ import annotations

from typing import Any

import numpy as np

from dataguard.adapters import Converted, select_rows


def unwrap(value: Any) -> Any:
    """Return ``value`` unchanged; numpy values need no unwrapping."""
    return value


def leading_dim(value: Any) -> int | None:
    """Return the batch dimension of an array-like, or ``None`` for scalars and non-arrays."""
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    try:
        return int(shape[0])
    except (TypeError, ValueError):
        return None


def convert(value: Any, indices: np.ndarray, batch_size: int) -> Converted:
    """Convert an array-like leaf; strings, scalars and arbitrary objects are skipped."""
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "__array__") and not isinstance(value, (str, bytes)):
        arr = np.asarray(value)
    else:
        return Converted()
    if arr.dtype.kind in "OUSV":
        return Converted()
    return Converted([("", select_rows(arr, indices, batch_size))])
