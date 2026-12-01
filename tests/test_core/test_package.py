"""Package-level guarantees: public API surface and framework-free imports."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

import dataguard


def test_public_api() -> None:
    assert {"Finding", "Session", "configure", "watch"} <= set(dataguard.__all__)
    assert dataguard.__version__ == "0.1.0rc1"


def test_watch_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        dataguard.watch([], role="training")
    with pytest.raises(TypeError):
        dataguard.watch(42)
    with pytest.raises(ValueError):
        dataguard.watch([], keras=True)


def test_importing_every_module_pulls_in_no_framework() -> None:
    # A fresh interpreter is needed: other tests in this process may have imported a framework.
    code = textwrap.dedent(
        """
        import importlib, pkgutil, sys
        import dataguard
        for mod in pkgutil.walk_packages(dataguard.__path__, "dataguard."):
            importlib.import_module(mod.name)
        loaded = sorted({"torch", "tensorflow", "jax"} & set(sys.modules))
        print(",".join(loaded))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""
