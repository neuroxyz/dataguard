"""Skip framework-marked tests when that framework is not installed."""

from __future__ import annotations

import importlib.util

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
