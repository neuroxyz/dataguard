"""Smoke test that runs only when torch is installed."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.torch


def test_torch_adapter_and_wrapper_import() -> None:
    importlib.import_module("torch")
    importlib.import_module("dataguard.adapters.torch")
    importlib.import_module("dataguard.wrappers.torch")
