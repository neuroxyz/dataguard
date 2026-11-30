"""Data checks. Importing this package registers every built-in check."""

from dataguard.checks import (
    channel_layout,
    empty_batch,
    label_consistency,
    label_learnability,
    labels,
    nonfinite,
    normalization,
    padding_mask,
    split_drift,
    split_overlap,
    tokenizer,
    val_augmentation,
)
from dataguard.checks.base import Check, CheckRegistry, register_check, registered_checks

__all__ = [
    "Check",
    "CheckRegistry",
    "channel_layout",
    "empty_batch",
    "label_consistency",
    "label_learnability",
    "labels",
    "nonfinite",
    "normalization",
    "padding_mask",
    "register_check",
    "registered_checks",
    "split_drift",
    "split_overlap",
    "tokenizer",
    "val_augmentation",
]
