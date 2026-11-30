"""Wrapper for iterables and iterators that yield JAX pytrees. JAX is imported lazily.

JAX has no standard loader, so any Python iterable or iterator works: grain loaders,
``tf.data`` ``.as_numpy_iterator()``, a PyTorch DataLoader feeding JAX, or a generator.
Iterator semantics are preserved: an iterator stays an iterator, an iterable stays
re-iterable. With multiple hosts only process 0 reports.
"""

from __future__ import annotations

import sys
from typing import Any

from dataguard.adapters import adapt
from dataguard.core.batchview import flatten_batch
from dataguard.core.session import Session
from dataguard.core.watcher import Watcher
from dataguard.wrappers import WatchedIterable, WatchedIterator


def _flatten(batch: Any) -> list[tuple[str, Any]]:
    # Registered pytree nodes (flax structs, custom classes) are only understood by jax itself.
    if "jax" in sys.modules:
        from dataguard.adapters.jax import tree_leaves_with_paths

        return tree_leaves_with_paths(batch)
    return flatten_batch(batch)


def _adapter(batch: Any, choose: Any) -> Any:
    return adapt(batch, choose, flatten=_flatten)


def process_index() -> int:
    """Return ``jax.process_index()`` if JAX is loaded, else 0."""
    if "jax" not in sys.modules:
        return 0
    import jax

    return int(jax.process_index())


def watch_iterable(
    source: Any, session: Session, role: str, spec: Any, options: dict[str, Any]
) -> WatchedIterable | WatchedIterator:
    """Wrap an iterable (re-iterable result) or an iterator (iterator result)."""
    try:
        if process_index() != 0:
            session.reporter.enabled = False
    except Exception as exc:
        session.internal_error("jax process index detection", exc)
    framework = "jax" if "jax" in sys.modules else "numpy"
    watcher = Watcher(session, role, framework, _adapter, spec, options)
    if iter(source) is source:
        return WatchedIterator(source, watcher)
    return WatchedIterable(source, watcher)
