"""Data checks. Importing this package registers every built-in check."""

from dataguard.checks import (
    channel_layout,
    empty_batch,
    labels,
    nonfinite,
    normalization,
    tokenizer,
)
from dataguard.checks.base import Check, CheckRegistry, register_check, registered_checks

__all__ = [
    "Check",
    "CheckRegistry",
    "channel_layout",
    "empty_batch",
    "labels",
    "nonfinite",
    "normalization",
    "register_check",
    "registered_checks",
    "tokenizer",
]
