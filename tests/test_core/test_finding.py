"""Finding validation, evidence sanitizing and deduplication."""

from __future__ import annotations

import numpy as np
import pytest

from dataguard.core.finding import Finding, FindingStore


def make(**kw: object) -> Finding:
    base: dict = dict(
        check_id="c",
        title="t",
        severity="warning",
        confidence=0.5,
        split="train",
        first_step=3,
        explanation="First sentence. Second one.",
        leaf="0",
    )
    base.update(kw)
    return Finding(**base)


def test_evidence_is_sanitized() -> None:
    f = make(
        evidence={
            "np": np.float32(1.5),
            "i": np.int64(2),
            "b": np.bool_(True),
            "none": None,
            "big": np.zeros((100, 100)),
            "small": np.arange(3),
            "s": "x" * 500,
            "nested": {"a": [1, 2] * 20},
            "obj": object(),
        }
    )
    ev = f.evidence
    assert ev["np"] == 1.5 and ev["i"] == 2 and ev["b"] is True and ev["none"] is None
    assert ev["big"].startswith("array(shape=(100, 100)")
    assert ev["small"] == [0, 1, 2]
    assert len(ev["s"]) == 200
    assert len(ev["nested"]["a"]) == 10
    assert isinstance(ev["obj"], str)


def test_validation_and_helpers() -> None:
    with pytest.raises(ValueError):
        make(severity="fatal")
    f = make(confidence=7)
    assert f.confidence == 1.0
    assert f.one_line() == "First sentence."
    assert make(explanation="Only one").one_line() == "Only one"
    assert f.to_dict()["check_id"] == "c"
    assert f.last_step == 3


def test_dedup_increments_count() -> None:
    store = FindingStore()
    first, new = store.add(make())
    assert new
    again, new = store.add(make(first_step=9, evidence={"x": 1}))
    assert not new and again is first
    assert first.count == 2 and first.first_step == 3 and first.last_step == 9
    assert first.evidence == {"x": 1}
    store.add(make(explanation="Now 10%. Updated."))
    assert first.explanation == "Now 10%. Updated."
    _, new = store.add(make(split="val"))
    assert new and len(store) == 2


def test_dedup_upgrades_severity() -> None:
    store = FindingStore()
    store.add(make(severity="info", confidence=0.3))
    stored, upgraded = store.add(make(severity="error", confidence=0.9, title="worse"))
    assert upgraded and stored.severity == "error" and stored.title == "worse"
    stored, upgraded = store.add(make(severity="warning", confidence=0.95))
    assert not upgraded and stored.severity == "error" and stored.confidence == 0.95
    stored, _ = store.add(make(severity="warning", confidence=0.1))
    assert stored.confidence == 0.95


def test_sorted_worst_first_and_clear() -> None:
    store = FindingStore()
    store.add(make(check_id="a", severity="info"))
    store.add(make(check_id="b", severity="error", first_step=10))
    store.add(make(check_id="c", severity="error", first_step=1))
    assert [f.check_id for f in store.all()] == ["c", "b", "a"]
    store.clear()
    assert store.all() == []
