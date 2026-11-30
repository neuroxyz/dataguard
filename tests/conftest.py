"""Skip framework-marked tests when that framework is not installed."""

from __future__ import annotations

import importlib.util
import os

# Two virtual CPU devices let the JAX tests exercise sharded arrays; must precede jax import.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pytest

_MARKER_MODULES = {"torch": "torch", "tf": "tensorflow", "jax": "jax"}


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, module in _MARKER_MODULES.items():
        if _installed(module):
            continue
        skip = pytest.mark.skip(reason=f"{module} is not installed")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)
