"""The Finding record describing one detected data-pipeline problem, and its deduplication."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SEVERITIES = ("info", "warning", "error")
SEVERITY_RANK = {name: i for i, name in enumerate(SEVERITIES)}

_MAX_STR = 200
_MAX_LIST = 10

EvidenceValue = Any


def _clean(value: Any, depth: int = 0) -> EvidenceValue:
    """Reduce evidence to small JSON-friendly values so raw data never leaks into reports."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    if isinstance(value, str):
        return value if len(value) <= _MAX_STR else value[: _MAX_STR - 3] + "..."
    if value is None:
        return None
    if depth >= 3:
        return _clean(repr(value), depth)
    if isinstance(value, np.ndarray):
        if value.size <= _MAX_LIST:
            return [_clean(v, depth + 1) for v in value.reshape(-1).tolist()]
        return f"array(shape={value.shape}, dtype={value.dtype})"
    if isinstance(value, Mapping):
        return {str(k): _clean(v, depth + 1) for k, v in list(value.items())[: _MAX_LIST * 2]}
    if isinstance(value, (list, tuple)):
        return [_clean(v, depth + 1) for v in list(value)[:_MAX_LIST]]
    return _clean(repr(value), depth)


@dataclass
class Finding:
    """One data-pipeline problem detected during training.

    Attributes:
        check_id: Id of the check that produced it, e.g. ``"normalization"``.
        title: Short headline, e.g. ``"Pixels are not scaled"``.
        severity: ``"error"``, ``"warning"`` or ``"info"``.
        confidence: How sure the check is, between 0 and 1.
        split: Split of the watcher that saw it.
        first_step: Step at which it was first seen.
        count: Number of sightings; repeats increment this instead of reporting again.
        evidence: Small numbers and short strings supporting the finding, never raw data.
        explanation: Two or three plain sentences: what is wrong and why it hurts training.
        fix: Framework name (``"torch"``, ``"tf"``, ``"jax"``) to a short code snippet.
        leaf: Path of the leaf involved, if any.
        code: Sub-type within the check, e.g. ``"pixels_not_scaled"``.
        last_step: Step of the most recent sighting.
    """

    check_id: str
    title: str
    severity: str
    confidence: float
    split: str
    first_step: int
    explanation: str
    evidence: dict[str, EvidenceValue] = field(default_factory=dict)
    fix: dict[str, str] = field(default_factory=dict)
    count: int = 1
    leaf: str | None = None
    code: str = ""
    last_step: int = -1

    def __post_init__(self) -> None:
        if self.severity not in SEVERITY_RANK:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        self.confidence = float(min(1.0, max(0.0, self.confidence)))
        self.evidence = {str(k): _clean(v) for k, v in self.evidence.items()}
        if self.last_step < 0:
            self.last_step = self.first_step

    @property
    def key(self) -> tuple[str, str, str, str]:
        """Deduplication key: check, sub-type, split and leaf."""
        return (self.check_id, self.code, self.split, self.leaf or "")

    @property
    def rank(self) -> int:
        """Numeric severity, higher is worse."""
        return SEVERITY_RANK[self.severity]

    def one_line(self) -> str:
        """Return the first sentence of the explanation."""
        text = self.explanation.strip()
        end = text.find(". ")
        return text if end < 0 else text[: end + 1]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return asdict(self)


class FindingStore:
    """Thread-safe collection of findings deduplicated by :attr:`Finding.key`."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str, str], Finding] = {}
        self._lock = threading.Lock()

    def add(self, finding: Finding) -> tuple[Finding, bool]:
        """Record a sighting.

        A repeat sighting increments the stored finding's count and refreshes its evidence; a
        sighting with higher severity or confidence upgrades it.

        Args:
            finding: The new sighting.

        Returns:
            The stored finding and whether it is new or was upgraded in severity, which means
            it deserves to be reported.
        """
        with self._lock:
            existing = self._items.get(finding.key)
            if existing is None:
                self._items[finding.key] = finding
                return finding, True
            existing.count += finding.count
            existing.last_step = max(existing.last_step, finding.last_step)
            existing.evidence = finding.evidence
            upgraded = finding.rank > existing.rank
            if upgraded or finding.confidence > existing.confidence:
                if upgraded:
                    existing.severity = finding.severity
                existing.confidence = max(existing.confidence, finding.confidence)
                existing.title = finding.title
                existing.explanation = finding.explanation
                existing.fix = finding.fix or existing.fix
            return existing, upgraded

    def all(self) -> list[Finding]:
        """Return findings sorted by severity (worst first), then first step."""
        with self._lock:
            items = list(self._items.values())
        return sorted(items, key=lambda f: (-f.rank, f.first_step, f.check_id))

    def clear(self) -> None:
        """Forget all findings."""
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
