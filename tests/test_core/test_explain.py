"""dg.explain prints a longer explanation for every registered check."""

from __future__ import annotations

import io

import pytest

import dataguard as dg
from dataguard.checks.base import registered_checks


@pytest.mark.parametrize("check_id", sorted(registered_checks()))
def test_explain_every_check(check_id: str) -> None:
    out = io.StringIO()
    text = dg.explain(check_id, file=out)
    assert out.getvalue().strip() == text
    assert text.startswith(f"{check_id}: ")
    assert "Config" in text and "min_batches" in text
    cls = registered_checks()[check_id]
    assert len(cls.description.split(". ")) >= 2
    assert set(cls.fixes) == {"torch", "tf", "jax"}


def test_explain_unknown_and_quiet(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(KeyError, match="known checks"):
        dg.explain("nope")
    assert dg.explain("nonfinite", file=False)
    assert capsys.readouterr().out == ""
