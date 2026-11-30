"""Convert PyTorch tensors to numpy. PyTorch is imported only when a tensor is seen.

Only the chosen items are gathered on the tensor's device and moved to the CPU, so batches
that are not inspected never trigger a device synchronization, and inspected ones transfer
at most ``max_items`` rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dataguard.adapters import Converted


def unwrap(value: Any) -> Any:
    """Return ``value`` unchanged."""
    return value


def leading_dim(value: Any) -> int | None:
    """Return the batch dimension of a tensor."""
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    return int(shape[0])


def convert(value: Any, indices: np.ndarray, batch_size: int) -> Converted:
    """Convert the chosen rows of a tensor to a numpy array."""
    import torch

    if not isinstance(value, torch.Tensor):
        return Converted()
    if value.is_sparse or value.layout != torch.strided:
        return Converted(note="sparse or non-strided tensor skipped")
    t = value.detach()
    if t.dim() > 0 and t.shape[0] == batch_size and len(indices) < batch_size:
        t = t.index_select(0, torch.as_tensor(indices, dtype=torch.long, device=t.device))
    if t.dtype in (torch.bfloat16, torch.float16):
        # numpy has no bfloat16, and float16 statistics overflow easily.
        t = t.float()
    return Converted([("", t.to("cpu").numpy())])
