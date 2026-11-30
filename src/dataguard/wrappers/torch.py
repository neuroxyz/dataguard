"""Wrapper for torch.utils.data.DataLoader. PyTorch is imported lazily.

The wrapper iterates the real DataLoader, so ``len()``, iteration order, ``num_workers``,
``pin_memory``, ``DistributedSampler.set_epoch`` and IterableDataset loaders all behave
exactly as without DataGuard. Attributes such as ``dataset``, ``sampler`` and ``batch_size``
are forwarded.
"""

from __future__ import annotations

import functools
from typing import Any

from dataguard.adapters import adapt
from dataguard.core.session import Session
from dataguard.core.watcher import Watcher
from dataguard.wrappers import WatchedIterable


class WatchedLoader(WatchedIterable):
    """Drop-in replacement for a ``torch.utils.data.DataLoader`` that inspects its batches."""


def is_torch_loader(obj: Any) -> bool:
    """Return whether ``obj`` is a PyTorch DataLoader (without importing torch needlessly)."""
    import sys

    if "torch" not in sys.modules:
        return False
    from torch.utils.data import DataLoader

    return isinstance(obj, DataLoader)


def distributed_rank() -> int:
    """Return this process's rank in an initialized process group, else 0."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank())
    return 0


def watch_torch(
    loader: Any, session: Session, role: str, spec: Any, options: dict[str, Any]
) -> WatchedLoader:
    """Wrap a DataLoader. In DDP every rank inspects, but only rank 0 reports."""
    try:
        if distributed_rank() != 0:
            session.reporter.enabled = False
    except Exception as exc:
        session.internal_error("torch.distributed rank detection", exc)
    watcher = Watcher(session, role, "torch", functools.partial(adapt), spec, options)
    return WatchedLoader(loader, watcher)
