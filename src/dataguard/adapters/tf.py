"""Convert TensorFlow values to numpy. TensorFlow is imported only when a tf value is seen.

Ragged tensors become a zero-padded array plus a derived ``.mask`` leaf. Sparse tensors are
skipped with a note. Values from ``tf.distribute`` (per-replica values) are inspected through
their first local replica only, so no cross-replica communication happens.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dataguard.adapters import Converted


def unwrap(value: Any) -> Any:
    """Return the first local replica of a distributed value, else ``value``."""
    values = getattr(value, "values", None)
    if (
        isinstance(values, tuple)
        and values
        and type(value).__name__
        in (
            "PerReplica",
            "Mirrored",
            "DistributedValues",
        )
    ):
        return values[0]
    return value


def leading_dim(value: Any) -> int | None:
    """Return the batch dimension of a tensor, ragged tensor or sparse tensor."""
    import tensorflow as tf

    if isinstance(value, tf.SparseTensor):
        return int(value.dense_shape[0])
    if isinstance(value, tf.RaggedTensor):
        return int(value.nrows())
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0 or shape[0] is None:
        return None
    return int(shape[0])


def convert(value: Any, indices: np.ndarray, batch_size: int) -> Converted:
    """Convert the chosen rows of a tf value to numpy arrays."""
    import tensorflow as tf

    if isinstance(value, tf.SparseTensor):
        return Converted(note="tf.SparseTensor is not inspected")
    take = batch_size > len(indices)
    if isinstance(value, tf.RaggedTensor):
        rows = tf.gather(value, indices) if take else value
        padded = rows.to_tensor()
        mask = tf.sequence_mask(rows.row_lengths(), maxlen=tf.shape(padded)[1])
        return Converted([("", _to_numpy(padded)), (".mask", mask.numpy().astype(np.int64))])
    if not isinstance(value, (tf.Tensor, tf.Variable)):
        return Converted()
    if value.dtype == tf.string:
        return Converted()
    if take and value.shape.rank and value.shape[0] == batch_size:
        value = tf.gather(value, indices)
    return Converted([("", _to_numpy(value))])


def _to_numpy(value: Any) -> np.ndarray:
    import tensorflow as tf

    if value.dtype in (tf.bfloat16, tf.float16):
        value = tf.cast(value, tf.float32)
    return np.asarray(value.numpy())
