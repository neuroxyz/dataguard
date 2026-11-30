"""Convert JAX arrays to numpy. JAX is imported only when a JAX value is seen.

Only addressable shards are read, so in multi-host training each process inspects its own
part of the batch and no cross-host gather is ever triggered.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dataguard.adapters import Converted, select_rows


def unwrap(value: Any) -> Any:
    """Return ``value`` unchanged."""
    return value


def local_array(value: Any) -> np.ndarray:
    """Return the part of a ``jax.Array`` held by this process as numpy.

    Shards that replicate the same index are read once; shards that split the leading axis
    are concatenated in order.
    """
    shards = list(value.addressable_shards)
    if value.is_fully_addressable and len(shards) <= 1:
        return np.asarray(value)
    unique: dict[str, Any] = {}
    for shard in shards:
        unique.setdefault(str(shard.index), shard)
    parts = list(unique.values())
    if len(parts) == 1:
        return np.asarray(parts[0].data)

    def start(shard: Any) -> int:
        first = shard.index[0] if shard.index else slice(None)
        return int(first.start or 0) if isinstance(first, slice) else 0

    parts.sort(key=start)
    if len({start(p) for p in parts}) != len(parts):
        # Sharded along a non-batch axis: one shard is still a faithful sample of items.
        return np.asarray(parts[0].data)
    return np.concatenate([np.asarray(p.data) for p in parts], axis=0)


def leading_dim(value: Any) -> int | None:
    """Return the global batch dimension of a JAX array."""
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    return int(shape[0])


def convert(value: Any, indices: np.ndarray, batch_size: int) -> Converted:
    """Convert the chosen local rows of a JAX array to numpy."""
    if not hasattr(value, "addressable_shards"):
        return Converted()
    arr = local_array(value)
    if arr.dtype.name == "bfloat16" or arr.dtype == np.float16:
        arr = arr.astype(np.float32)
    if arr.ndim > 0 and arr.shape[0] != batch_size:
        # Multi-host: this process only holds part of the batch; sample within it.
        local = indices[indices < arr.shape[0]]
        return Converted([("", np.asarray(arr[local]))])
    return Converted([("", select_rows(arr, indices, batch_size))])


def tree_leaves_with_paths(tree: Any) -> list[tuple[str, Any]]:
    """Flatten a pytree into ``(dotted_path, leaf)`` pairs with ``jax.tree_util``."""
    import jax

    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    out = []
    for key_path, leaf in flat:
        parts = [_key_name(k) for k in key_path]
        out.append((".".join(parts) if parts else "batch", leaf))
    return out


def _key_name(key: Any) -> str:
    for attr in ("key", "idx", "name"):
        if hasattr(key, attr):
            return str(getattr(key, attr))
    return str(key)
