"""Reporter modes, summary table and JSON/HTML exports."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from dataguard.core.finding import Finding
from dataguard.core.report import (
    DataGuardError,
    Reporter,
    findings_from_json,
    format_finding,
    render_html,
)


def make(severity: str = "error", check_id: str = "nonfinite", **kw: object) -> Finding:
    base: dict = dict(
        check_id=check_id,
        title="NaN values",
        severity=severity,
        confidence=0.9,
        split="train",
        first_step=4,
        explanation="Found NaN. It poisons the loss.",
        evidence={"fraction": 0.25},
        fix={"torch": "x = torch.nan_to_num(x)\n# then retry", "tf": "x = tf.where(...)"},
        leaf="0",
    )
    base.update(kw)
    return Finding(**base)


def test_format_finding_filters_framework() -> None:
    text = format_finding(make(), "torch")
    assert "DataGuard [error] nonfinite" in text and "leaf '0'" in text
    assert "fix (torch): x = torch.nan_to_num(x)" in text and "# then retry" in text
    assert "fix (tf)" not in text
    assert "fix (tf)" in format_finding(make())


def test_warn_mode_logs_once(caplog: pytest.LogCaptureFixture) -> None:
    rep = Reporter("warn")
    with caplog.at_level(logging.INFO, logger="dataguard"):
        rep.report(make())
        rep.report(make())
        rep.report(make(severity="info", check_id="other"))
    assert caplog.text.count("DataGuard [error]") == 1
    assert "DataGuard [info]" in caplog.text
    assert rep.findings()[0].count == 2


def test_silent_mode_collects_without_logging(caplog: pytest.LogCaptureFixture) -> None:
    rep = Reporter("silent")
    with caplog.at_level(logging.INFO, logger="dataguard"):
        rep.report(make())
    assert caplog.text == "" and len(rep.findings()) == 1
    rep.raise_pending()


def test_raise_mode_raises_on_error_only() -> None:
    rep = Reporter("raise")
    rep.report(make(severity="warning", check_id="w"))
    rep.raise_pending()
    rep.report(make())
    with pytest.raises(DataGuardError) as info:
        rep.raise_pending()
    assert info.value.finding.check_id == "nonfinite"
    rep.raise_pending()


def test_invalid_mode() -> None:
    with pytest.raises(ValueError):
        Reporter("loud")


def test_summary_table() -> None:
    rep = Reporter("silent")
    assert rep.summary(print_it=False) == "DataGuard: no findings."
    rep.report(make())
    rep.report(make(severity="info", check_id="labels", split="val", first_step=12))
    out = io.StringIO()
    text = rep.summary(file=out)
    assert out.getvalue().strip() == text
    lines = text.splitlines()
    assert lines[0].split() == [
        "severity",
        "check",
        "split",
        "first",
        "step",
        "count",
        "explanation",
    ]
    assert lines[2].startswith("error") and "Found NaN." in lines[2]
    assert "It poisons" not in text
    assert lines[3].startswith("info")


def test_summary_with_rich() -> None:
    rep = Reporter("silent", rich=True)
    rep.report(make())
    out = io.StringIO()
    rep.summary(file=out)
    assert "nonfinite" in out.getvalue()


def test_rich_announce(capsys: pytest.CaptureFixture[str]) -> None:
    Reporter("warn", rich=True).report(make())
    assert "nonfinite" in capsys.readouterr().err


def test_disabled_reporter_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    rep = Reporter("warn")
    rep.enabled = False
    rep.report(make())
    rep.summary()
    assert capsys.readouterr().out == ""


def test_json_roundtrip(tmp_path: Path) -> None:
    rep = Reporter("silent")
    rep.report(make())
    path = rep.to_json(tmp_path / "r.json")
    data = findings_from_json(path)
    assert data[0]["check_id"] == "nonfinite" and data[0]["evidence"] == {"fraction": 0.25}
    assert json.loads(path.read_text())["findings"][0]["count"] == 1


def test_html_is_self_contained_and_escaped(tmp_path: Path) -> None:
    rep = Reporter("silent")
    rep.report(make(explanation="<script>alert(1)</script> bad."))
    page = rep.to_html(tmp_path / "r.html").read_text()
    assert page.startswith("<!doctype html>")
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "http://" not in page and "https://" not in page
    assert "torch.nan_to_num" in page
    assert "No findings" in render_html([])
