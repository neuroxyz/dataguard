"""Top-level entry point that dispatches a loader to the matching framework wrapper."""

from __future__ import annotations

from typing import Any, TypeVar

T = TypeVar("T")


def watch(loader: T, role: str = "train", **options: Any) -> T:
    """Wrap ``loader`` so DataGuard can inspect the batches it yields.

    Args:
        loader: A PyTorch DataLoader, a tf.data.Dataset, or any iterable of pytrees.
        role: The split the loader serves: "train", "val" or "test".
        **options: Loader-specific settings such as ``spec``, ``num_classes`` or ``pad_id``.

    Returns:
        A wrapper that yields exactly the same batches as ``loader``.

    Raises:
        NotImplementedError: Always, until the framework wrappers are implemented.
    """
    raise NotImplementedError("watch() is not implemented yet")
