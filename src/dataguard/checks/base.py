"""Check base class and the registry used to enable, disable and configure checks.

A check is a class with an ``id`` that decides whether it applies to a batch and returns
findings. Decorate it with :func:`register_check` to make it available to every session.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar, TypeVar

from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

_REGISTRY: dict[str, type[Check]] = {}

C = TypeVar("C", bound="type[Check]")


class Check:
    """Base class for all checks.

    Subclasses set ``id``, ``title`` and ``default_config`` and implement :meth:`applies_to`
    and :meth:`run`. ``description`` and ``fixes`` feed :func:`dataguard.explain`.
    """

    id: ClassVar[str] = ""
    title: ClassVar[str] = ""
    description: ClassVar[str] = ""
    fixes: ClassVar[dict[str, str]] = {}
    default_config: ClassVar[dict[str, Any]] = {}

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = {"min_batches": 3, **self.default_config, **(config or {})}

    def applies_to(self, view: BatchView) -> bool:
        """Return whether this check has anything to look at in ``view``."""
        return True

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Inspect one batch and return new sightings of problems."""
        raise NotImplementedError

    def option(self, view: BatchView, name: str, default: Any = None) -> Any:
        """Return a watcher option (e.g. ``pad_id``) or, failing that, this check's config."""
        value = view.meta.get(name)
        if value is None:
            value = self.config.get(name, default)
        return value

    def confirm(self, state: StateStore, view: BatchView, key: str, hit: bool) -> bool:
        """Track a symptom across batches and say when it is consistent enough to report.

        Args:
            state: Session state.
            view: The current batch.
            key: Name of the symptom, e.g. ``"pixels_not_scaled:0"``.
            hit: Whether the symptom is present in this batch.

        Returns:
            ``True`` once the symptom was present in at least ``min_batches`` inspected batches
            and in at least half of those seen, and it is present now.
        """
        counts = state.get(("confirm", self.id, view.split, key), lambda: [0, 0])
        counts[1] += 1
        if hit:
            counts[0] += 1
        hits, seen = counts
        return bool(hit and hits >= int(self.config["min_batches"]) and hits * 2 >= seen)

    def finding(
        self,
        view: BatchView,
        *,
        title: str,
        severity: str,
        explanation: str,
        fix: dict[str, str],
        evidence: dict[str, Any] | None = None,
        confidence: float = 0.9,
        leaf: Leaf | str | None = None,
        code: str = "",
    ) -> Finding:
        """Build a :class:`Finding` for ``view`` with this check's id."""
        leaf_name = leaf.name if isinstance(leaf, Leaf) else leaf
        return Finding(
            check_id=self.id,
            title=title,
            severity=severity,
            confidence=confidence,
            split=view.split,
            first_step=view.step,
            explanation=explanation,
            evidence=dict(evidence or {}),
            fix=dict(fix),
            leaf=leaf_name,
            code=code or self.id,
        )


def register_check(cls: C) -> C:
    """Class decorator that adds a check to the global registry.

    Raises:
        ValueError: If the class has no id or the id is already taken by another class.
    """
    if not cls.id:
        raise ValueError(f"{cls.__name__} must define a non-empty id")
    existing = _REGISTRY.get(cls.id)
    if existing is not None and existing.__qualname__ != cls.__qualname__:
        raise ValueError(f"check id {cls.id!r} is already registered by {existing.__name__}")
    _REGISTRY[cls.id] = cls
    return cls


def registered_checks() -> dict[str, type[Check]]:
    """Return a copy of the global registry, id to class."""
    _load_builtin_checks()
    return dict(_REGISTRY)


def _load_builtin_checks() -> None:
    import dataguard.checks  # noqa: F401  (importing the package registers built-in checks)


class CheckRegistry:
    """Per-session set of check instances with enable/disable state and config."""

    def __init__(
        self,
        config: dict[str, dict[str, Any]] | None = None,
        disabled: Iterable[str] = (),
    ) -> None:
        self._config = {k: dict(v) for k, v in (config or {}).items()}
        self._disabled = set(disabled)
        self._instances: dict[str, Check] = {}

    def _instance(self, check_id: str) -> Check:
        if check_id not in self._instances:
            cls = registered_checks()[check_id]
            self._instances[check_id] = cls(self._config.get(check_id))
        return self._instances[check_id]

    def active(self) -> list[Check]:
        """Return instances of all enabled checks."""
        return [self._instance(cid) for cid in registered_checks() if cid not in self._disabled]

    def get(self, check_id: str) -> Check:
        """Return the instance of ``check_id``."""
        self._require(check_id)
        return self._instance(check_id)

    def enable(self, check_id: str) -> None:
        """Enable a check."""
        self._require(check_id)
        self._disabled.discard(check_id)

    def disable(self, check_id: str) -> None:
        """Disable a check for the rest of the session."""
        self._require(check_id)
        self._disabled.add(check_id)

    def is_enabled(self, check_id: str) -> bool:
        """Return whether ``check_id`` is enabled."""
        return check_id in registered_checks() and check_id not in self._disabled

    def configure(self, check_id: str, **options: Any) -> None:
        """Update the config of one check; takes effect immediately."""
        self._require(check_id)
        self._config.setdefault(check_id, {}).update(options)
        if check_id in self._instances:
            self._instances[check_id].config.update(options)

    def _require(self, check_id: str) -> None:
        if check_id not in registered_checks():
            known = ", ".join(sorted(registered_checks()))
            raise KeyError(f"unknown check {check_id!r}; known checks: {known}")
