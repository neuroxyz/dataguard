"""Array helpers shared by checks. numpy only."""

from __future__ import annotations

from typing import Any

import numpy as np

from dataguard.core.batchview import BatchView, Leaf

Array = np.ndarray[Any, Any]


def channel_last(leaf: Leaf) -> Array:
    """Return an image leaf as ``(items, pixels, channels)``; grayscale gets one channel."""
    arr = np.asarray(leaf.array, dtype=np.float64)
    if arr.ndim == 3:
        return arr.reshape(arr.shape[0], -1, 1)
    if arr.ndim != 4:
        return arr.reshape(arr.shape[0], -1, 1)
    axis = leaf.channel_axis
    if axis is None:
        axis = 3 if arr.shape[3] <= arr.shape[1] else 1
    moved = np.moveaxis(arr, axis, -1)
    return moved.reshape(moved.shape[0], -1, moved.shape[-1])


def pixel_values(leaf: Leaf) -> Array:
    """Return an image leaf as ``(values, channels)``."""
    x = channel_last(leaf)
    return x.reshape(-1, x.shape[-1])


def item_channel_means(leaf: Leaf) -> Array:
    """Per-item, per-channel mean of an image leaf: ``(items, channels)``."""
    x = channel_last(leaf)
    with np.errstate(invalid="ignore"):
        return np.asarray(np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=1))


def finite(arr: Array) -> Array:
    """Return the finite values of ``arr`` as a flat array."""
    flat = np.asarray(arr).reshape(-1)
    if np.issubdtype(flat.dtype, np.floating):
        return np.asarray(flat[np.isfinite(flat)])
    return flat


def class_ids(leaf: Leaf, ignore_index: int | None) -> Array | None:
    """Per-item class ids of a label leaf, or ``None`` if it is not a classification label.

    1-D integer labels are returned as is; one-hot or soft rows are reduced by argmax.
    """
    arr = np.asarray(leaf.array)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 1 and (leaf.is_integer or _integer_valued(arr)):
        ids = arr.astype(np.int64)
        return ids if ignore_index is None else ids[ids != ignore_index]
    if arr.ndim == 2 and leaf.is_float and arr.shape[1] >= 2 and np.isfinite(arr).all():
        return np.asarray(arr.argmax(axis=1).astype(np.int64))
    return None


def _integer_valued(arr: Array) -> bool:
    return bool(arr.size and np.isfinite(arr).all() and np.all(arr == np.round(arr)))


def edge_runs(ids: Array, value: int) -> tuple[Array, Array]:
    """Lengths of the leading and trailing runs of ``value`` in each row of a 2-D array."""
    eq = np.asarray(ids) == value
    width = eq.shape[1]
    lead = np.where(eq.all(axis=1), width, np.argmin(eq, axis=1))
    trail = np.where(eq.all(axis=1), width, np.argmin(eq[:, ::-1], axis=1))
    return lead.astype(np.int64), trail.astype(np.int64)


def infer_pad_id(ids: Array) -> int | None:
    """Guess the pad id as the value forming edge runs of length >= 2 in most padded rows."""
    arr = np.asarray(ids)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None
    candidates: list[int] = []
    for row in arr:
        if row[-1] == row[-2]:
            candidates.append(int(row[-1]))
        elif row[0] == row[1]:
            candidates.append(int(row[0]))
    if len(candidates) < max(2, arr.shape[0] // 10):
        return None
    values, counts = np.unique(candidates, return_counts=True)
    return int(values[np.argmax(counts)])


def pad_positions(ids: Array, pad_id: int) -> tuple[Array, Array, Array]:
    """Boolean mask of edge padding plus per-row leading and trailing pad run lengths.

    Only runs at the edges count, so a pad id that doubles as a real token (tokenizers that
    set ``pad = eos``) inside the text is not mistaken for padding.
    """
    lead, trail = edge_runs(ids, pad_id)
    width = np.asarray(ids).shape[1]
    cols = np.arange(width)[None, :]
    is_pad = (cols < lead[:, None]) | (cols >= width - trail[:, None])
    return is_pad, lead, trail


def token_mask_pairs(view: BatchView) -> list[tuple[Leaf, Leaf]]:
    """Pair each token leaf with the first mask leaf of the same shape."""
    pairs = []
    masks = view.masks()
    for tok in view.tokens():
        for mask in masks:
            if mask.array.shape == tok.array.shape:
                pairs.append((tok, mask))
                break
    return pairs


def fmt_pct(x: float) -> str:
    """Format a fraction as a percentage for explanations."""
    return f"{100 * x:.1f}%" if x < 0.995 else "100%"


def item_hashes(leaf: Leaf, pad_id: int | None) -> list[int]:
    """Exact hash of every item of an input leaf; token items are hashed without padding."""
    from dataguard.core.fingerprint import exact_hash, strip_pad

    arr = np.asarray(leaf.array)
    if leaf.role == "tokens" and arr.ndim == 2:
        pad = pad_id if pad_id is not None else infer_pad_id(arr)
        return [exact_hash(strip_pad(row, pad).astype(np.int64)) for row in arr]
    return [exact_hash(item) for item in arr]


def resolved_pad_id(view: BatchView, leaf: Leaf) -> int | None:
    """``pad_id`` from the watcher options, else inferred from the token leaf."""
    pad = view.meta.get("pad_id")
    if pad is not None:
        return int(pad)
    return infer_pad_id(np.asarray(leaf.array)) if leaf.role == "tokens" else None


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
