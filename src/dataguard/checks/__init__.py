"""Data checks. Importing this package registers every built-in check."""

from dataguard.checks import empty_batch
from dataguard.checks.base import Check, CheckRegistry, register_check, registered_checks

__all__ = ["Check", "CheckRegistry", "empty_batch", "register_check", "registered_checks"]
