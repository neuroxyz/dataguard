"""Wrappers for tf.data datasets in custom loops and Keras fit. TensorFlow is imported lazily.

* Custom loops: the wrapper's ``__iter__`` wraps ``iter(ds)`` and inspects eager batches.
* ``model.fit``: with ``keras=True`` the wrapper is turned back into a ``tf.data.Dataset``
  via ``Dataset.from_generator`` with the original ``element_spec``, so ``fit()`` works
  unchanged. Batches then pass through a Python generator, which costs some of tf.data's
  pipelining; the benchmark measures this overhead.
* Distributed datasets from ``tf.distribute`` are accepted; only local replica values are
  inspected.
"""

from __future__ import annotations

import functools
from typing import Any

from dataguard.adapters import adapt
from dataguard.core.session import Session
from dataguard.core.watcher import Watcher
from dataguard.wrappers import WatchedIterable


class WatchedDataset(WatchedIterable):
    """Iterable wrapper around a ``tf.data.Dataset`` or distributed dataset."""


def is_tf_dataset(obj: Any) -> bool:
    """Return whether ``obj`` is a tf.data or tf.distribute dataset."""
    import sys

    if "tensorflow" not in sys.modules:
        return False
    import tensorflow as tf

    distributed = getattr(tf.distribute, "DistributedDataset", ())
    return isinstance(obj, tf.data.Dataset) or (bool(distributed) and isinstance(obj, distributed))


def keras_dataset(watched: WatchedDataset) -> Any:
    """Return a ``tf.data.Dataset`` that yields the watched dataset's batches."""
    import tensorflow as tf

    ds = watched._wrapped
    out = tf.data.Dataset.from_generator(lambda: iter(watched), output_signature=ds.element_spec)
    cardinality = int(ds.cardinality())
    if cardinality >= 0:
        out = out.apply(tf.data.experimental.assert_cardinality(cardinality))
    return out.prefetch(tf.data.AUTOTUNE)


def watch_tf(
    ds: Any, session: Session, role: str, spec: Any, options: dict[str, Any], keras: bool
) -> Any:
    """Wrap a tf.data dataset for a custom loop, or for Keras when ``keras=True``."""
    watcher = Watcher(session, role, "tf", functools.partial(adapt), spec, options)
    watched = WatchedDataset(ds, watcher)
    if not keras:
        return watched
    import tensorflow as tf

    if not isinstance(ds, tf.data.Dataset):
        raise TypeError("keras=True needs a tf.data.Dataset; Keras distributes it itself")
    return keras_dataset(watched)
