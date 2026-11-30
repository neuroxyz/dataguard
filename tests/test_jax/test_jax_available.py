"""Smoke test that runs only when jax is installed."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.jax


def test_jax_adapter_and_wrapper_import() -> None:
    importlib.import_module("jax")
    importlib.import_module("dataguard.adapters.jax")
    importlib.import_module("dataguard.wrappers.jax")
