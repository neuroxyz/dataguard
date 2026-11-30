"""Shared fixtures for core tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from dataguard.core import session as session_mod


@pytest.fixture(autouse=True)
def _fresh_default_session() -> Iterator[None]:
    session_mod.reset_default_session()
    yield
    session_mod.reset_default_session()
