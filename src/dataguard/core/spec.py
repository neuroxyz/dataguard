"""Leaf roles and their inference from real batches.

A role tells the checks what a leaf means: ``image``, ``tokens``, ``mask``, ``label``,
``tabular`` or ``ignore``. Users can declare roles with a spec in either direction::

    spec={"image": "0", "label": "1"}            # role -> path
    spec={"input_ids": "tokens", "y": "label"}   # path -> role

Anything not declared is inferred from names, dtypes and shapes.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger("dataguard")

ROLES = ("image", "tokens", "mask", "label", "tabular", "ignore")
LAYOUTS = ("NCHW", "NHWC")

_TOKEN_KEYS = ("input_ids", "token_ids", "tokens", "ids")
_MASK_KEYS = ("attention_mask", "padding_mask", "mask")
_LABEL_KEYS = ("labels", "label", "targets", "target", "y")
_IMAGE_KEYS = ("pixel_values", "images", "image", "img", "pixels")
_IGNORE_KEYS = ("token_type_ids", "position_ids", "index", "idx", "id")


class SpecError(ValueError):
    """Raised when a user-provided spec does not match the batch structure."""


@dataclass
class RoleInference:
    """Result of role inference.

    Attributes:
        roles: Leaf path to role.
        layouts: Leaf path to image layout (``"NCHW"``, ``"NHWC"`` or ``None``).
        confidence: Leaf path to a confidence between 0 and 1.
        sources: Leaf path to how the role was decided (``"spec"``, ``"name"``, ``"shape"``).
    """

    roles: dict[str, str] = field(default_factory=dict)
    layouts: dict[str, str | None] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        """Return a one-line human-readable summary of the mapping."""
        parts = []
        for path, role in self.roles.items():
            layout = self.layouts.get(path)
            extra = f" {layout}" if layout else ""
            parts.append(f"{path}={role}{extra} ({self.confidence[path]:.2f})")
        return ", ".join(parts)


def parse_spec(spec: Mapping[str, Any], paths: Sequence[str]) -> dict[str, str]:
    """Normalize a user spec to a ``path -> role`` mapping and validate it.

    Args:
        spec: Either ``{role: path_or_paths}`` or ``{path: role}``.
        paths: Leaf paths available in the batch.

    Returns:
        Mapping from leaf path to role.

    Raises:
        SpecError: If a role is unknown, a path does not exist, or the spec mixes both forms.
    """
    available = list(paths)
    keys_are_roles = all(k in ROLES for k in spec)
    values_are_roles = all(isinstance(v, str) and v in ROLES for v in spec.values())
    mapping: dict[str, str] = {}
    if keys_are_roles and not (values_are_roles and all(k in available for k in spec)):
        for role, target in spec.items():
            targets = [target] if isinstance(target, (str, int)) else list(target)
            for t in targets:
                mapping[str(t)] = role
    elif values_are_roles:
        mapping = {str(k): str(v) for k, v in spec.items()}
    else:
        bad = [v for v in spec.values() if not (isinstance(v, str) and v in ROLES)]
        raise SpecError(
            f"Could not read spec {dict(spec)!r}: use {{role: path}} or {{path: role}} with "
            f"roles from {', '.join(ROLES)}. Unrecognized: {bad!r}."
        )
    missing = [p for p in mapping if p not in available]
    if missing:
        raise SpecError(
            f"Spec refers to path(s) {missing!r} that are not in the batch. "
            f"Available paths: {available!r}."
        )
    return mapping


def _last_key(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower()


def _name_role(path: str) -> str | None:
    key = _last_key(path)
    if key in _IGNORE_KEYS:
        return "ignore"
    if any(k in key for k in ("input_ids", "token_ids")) or key in _TOKEN_KEYS:
        return "tokens"
    if any(k in key for k in ("attention_mask", "padding_mask")) or key in _MASK_KEYS:
        return "mask"
    if key in _LABEL_KEYS or key.endswith("_label") or key.endswith("_labels"):
        return "label"
    if key in _IMAGE_KEYS or key.endswith("_image") or key.endswith("_images"):
        return "image"
    return None


def image_layout(shape: tuple[int, ...]) -> str | None:
    """Guess the layout of a 4-D image batch from its shape.

    The channel axis is the one of size 1, 3 or 4 at position 1 or 3; when both qualify the
    other axis that looks spatial wins.

    Args:
        shape: Array shape.

    Returns:
        ``"NCHW"``, ``"NHWC"`` or ``None`` when neither axis looks like channels.
    """
    if len(shape) != 4:
        return None
    first, last = shape[1] in (1, 3, 4), shape[3] in (1, 3, 4)
    if first and not last:
        return "NCHW"
    if last and not first:
        return "NHWC"
    if first and last:
        # e.g. (B, 3, 32, 3) is a 3-channel NCHW image of width 3; prefer the smaller channel axis.
        return "NCHW" if shape[1] <= shape[3] else "NHWC"
    return None


def _looks_like_image(arr: np.ndarray[Any, Any]) -> bool:
    if arr.ndim != 4:
        return False
    if not (np.issubdtype(arr.dtype, np.floating) or arr.dtype == np.uint8):
        return False
    if image_layout(arr.shape) is not None:
        return True
    # Swapped axes such as (B, 224, 3, 224) are still images; channel_layout reports them.
    return arr.shape[2] in (1, 3) and min(arr.shape[1], arr.shape[3]) >= 8


def _is_binary(arr: np.ndarray[Any, Any]) -> bool:
    if arr.size == 0:
        return False
    sample = arr.reshape(-1)[:4096]
    return bool(np.isin(sample, (0, 1)).all())


def _looks_one_hot(arr: np.ndarray[Any, Any]) -> bool:
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.size == 0:
        return False
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    if arr.min() < 0 or arr.max() > 1:
        return False
    sums = arr.sum(axis=1)
    return bool(np.allclose(sums, 1.0, atol=1e-3))


def _shape_role(arr: np.ndarray[Any, Any]) -> tuple[str, float]:
    is_float = np.issubdtype(arr.dtype, np.floating)
    is_int = np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_
    if _looks_like_image(arr):
        return "image", 0.85
    if arr.ndim == 3 and is_float and min(arr.shape[1], arr.shape[2]) >= 8:
        return "image", 0.6
    if arr.ndim == 2 and is_float:
        return "tabular", 0.6
    if arr.ndim == 2 and is_int and arr.shape[1] > 1:
        return "tokens", 0.5
    if arr.ndim == 1 and is_int:
        return "label", 0.5
    return "ignore", 0.3


def infer_roles(
    leaves: Sequence[tuple[str, np.ndarray[Any, Any]]],
    spec: Mapping[str, Any] | None = None,
    log: bool = True,
) -> RoleInference:
    """Infer the role of every leaf of a batch.

    Declared roles from ``spec`` win. Otherwise names decide (``input_ids`` -> tokens,
    ``attention_mask`` -> mask, ``label``/``target``/``y`` -> label, ``image``/``pixel_values``
    -> image), then position (in an ``(x, y)`` tuple the last element is the label), then shape
    and dtype (4-D float with 1 or 3 channels -> image, 2-D float -> tabular, 2-D int -> tokens,
    1-D int -> label). A 2-D binary integer leaf with the same shape as a token leaf is a mask.

    Args:
        leaves: ``(path, array)`` pairs of one batch.
        spec: Optional user spec, see :func:`parse_spec`.
        log: Log the inferred mapping at INFO level.

    Returns:
        The roles, image layouts and confidences.
    """
    result = RoleInference()
    paths = [p for p, _ in leaves]
    arrays = dict(leaves)
    declared = parse_spec(spec, paths) if spec else {}

    top_level = [p for p in paths if "." not in p]
    positional = len(top_level) >= 2 and all(p.isdigit() for p in top_level)

    for path, arr in leaves:
        if path in declared:
            role, conf, source = declared[path], 1.0, "spec"
        elif (named := _name_role(path)) is not None:
            role, conf, source = named, 0.95, "name"
        elif positional and path == top_level[-1] and _label_candidate(arr):
            role, conf, source = "label", 0.8, "position"
        else:
            role, conf = _shape_role(arr)
            source = "shape"
        result.roles[path] = role
        result.confidence[path] = conf
        result.sources[path] = source

    # A binary int matrix shaped like the token ids is far more likely a mask than more tokens.
    for path, role in list(result.roles.items()):
        arr = arrays[path]
        if (
            role == "tokens"
            and result.sources[path] == "shape"
            and _is_binary(arr)
            and any(arr.shape == s for p, s in _other_token_shapes(result, arrays, path))
        ):
            result.roles[path] = "mask"
            result.confidence[path] = 0.7

    for path, role in result.roles.items():
        arr = arrays[path]
        result.layouts[path] = image_layout(arr.shape) if role == "image" else None

    if log:
        logger.info("DataGuard inferred batch roles: %s", result.describe())
    return result


def _other_token_shapes(
    result: RoleInference, arrays: Mapping[str, np.ndarray[Any, Any]], path: str
) -> list[tuple[str, tuple[int, ...]]]:
    return [
        (p, arrays[p].shape)
        for p, r in result.roles.items()
        if r == "tokens" and p != path and not _is_binary(arrays[p])
    ]


def _label_candidate(arr: np.ndarray[Any, Any]) -> bool:
    if arr.ndim == 0:
        return False
    if arr.ndim == 1:
        return True
    if arr.ndim != 2:
        return False
    if np.issubdtype(arr.dtype, np.integer):
        # Sequence labels use a negative ignore index (e.g. -100) that token ids never contain.
        return bool(arr.shape[1] == 1 or (arr.size > 0 and arr.min() < 0))
    # Multi-hot or malformed one-hot rows are still labels when they sit in the label slot.
    return _looks_one_hot(arr) or (arr.shape[1] >= 2 and _is_binary(arr))
