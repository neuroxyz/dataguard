"""Package-level guarantees: public API surface and framework-free imports."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

import dataguard


def test_public_api() -> None:
    assert set(dataguard.__all__) == {"Finding", "Session", "__version__", "configure", "watch"}
    assert dataguard.__version__ == "0.0.1"


def test_stubs_are_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        dataguard.watch([])
    with pytest.raises(NotImplementedError):
        dataguard.configure()
    with pytest.raises(NotImplementedError):
        dataguard.Session()
    with pytest.raises(NotImplementedError):
        dataguard.Finding()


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
