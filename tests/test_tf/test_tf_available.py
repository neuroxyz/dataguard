"""Smoke test that runs only when tensorflow is installed."""

from __future__ import annotations

import importlib

import pytest

pytestmark = pytest.mark.tf


def test_tf_adapter_and_wrapper_import() -> None:
    importlib.import_module("tensorflow")
    importlib.import_module("dataguard.adapters.tf")
    importlib.import_module("dataguard.wrappers.tf")
