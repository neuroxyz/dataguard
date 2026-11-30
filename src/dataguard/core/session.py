"""Session that owns the reporter, sampling policy, shared state and registered watchers.

Every watched loader belongs to a session. Watchers of different splits in the same session
see each other's state, which is what lets checks compare training and validation data. A
default global session is created on first use; ``with dg.Session(...)`` makes a session the
current one for loaders watched inside the block and prints a summary on exit.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from dataguard.core.batchview import BatchView
from dataguard.core.finding import Finding
from dataguard.core.report import Reporter
from dataguard.core.sampler import Sampler, SamplingPolicy
from dataguard.core.stats import StateStore

logger = logging.getLogger("dataguard")

_POLICY_FIELDS = set(SamplingPolicy.__dataclass_fields__)


class Session:
    """Collects findings from every loader watched within it.

    Args:
        mode: ``"warn"`` (log findings), ``"raise"`` (raise on the first error) or
            ``"silent"``.
        policy: Sampling policy; individual fields can also be passed as keyword arguments.
        rich: Print findings and the summary with rich when it is installed.
        checks: Per-check config, e.g. ``{"labels": {"ignore_index": -1}}``.
        disable: Ids of checks to turn off.
        memory_budget_mb: Upper bound for fingerprint and feature stores.
        summary_on_exit: Print :meth:`summary` when leaving a ``with`` block.
        **policy_options: Fields of :class:`SamplingPolicy` such as ``every=10``.
    """

    def __init__(
        self,
        mode: str = "warn",
        policy: SamplingPolicy | None = None,
        rich: bool = False,
        checks: dict[str, dict[str, Any]] | None = None,
        disable: Iterable[str] = (),
        memory_budget_mb: float = 200.0,
        summary_on_exit: bool = True,
        **policy_options: Any,
    ) -> None:
        from dataguard.checks.base import CheckRegistry

        unknown = set(policy_options) - _POLICY_FIELDS
        if unknown:
            raise TypeError(f"unknown Session option(s): {sorted(unknown)}")
        base = policy or SamplingPolicy()
        if policy_options:
            base = SamplingPolicy(**{**base.__dict__, **policy_options})
        if mode == "raise":
            # Errors must surface on the training thread right away, so inspect inline.
            base = SamplingPolicy(**{**base.__dict__, "async_": False})
        self.policy = base
        self.reporter = Reporter(mode=mode, rich=rich)
        self.sampler = Sampler(self.policy)
        self.state = StateStore()
        self.registry = CheckRegistry(config=checks, disabled=disable)
        self.memory_budget_mb = float(memory_budget_mb)
        self.state.get(("memory_budget_mb",), lambda: self.memory_budget_mb)
        self.summary_on_exit = summary_on_exit
        self.watchers: dict[str, list[Any]] = defaultdict(list)
        self._lock = threading.RLock()
        self._internal_errors: set[str] = set()
        self._check_cost: dict[str, float] = {}
        self._check_calls: dict[str, int] = defaultdict(int)
        self._previous: Session | None = None

    @property
    def mode(self) -> str:
        """The reporting mode."""
        return self.reporter.mode

    def register_watcher(self, watcher: Any) -> None:
        """Attach a watcher; it is grouped by its ``role`` attribute."""
        with self._lock:
            self.watchers[str(watcher.role)].append(watcher)

    def submit(self, view: BatchView) -> bool:
        """Queue ``view`` for inspection; returns ``False`` if it was skipped."""
        return self.sampler.submit(lambda: self.inspect(view))

    def inspect(self, view: BatchView) -> list[Finding]:
        """Run every enabled check on ``view`` and report what they find.

        A check that raises is disabled for the rest of the session and the error is logged
        once; the exception never reaches the training loop.

        Returns:
            The findings produced for this batch.
        """
        found: list[Finding] = []
        with self._lock:
            for check in self.registry.active():
                if not self._within_budget(check.id):
                    continue
                start = time.perf_counter()
                try:
                    if not check.applies_to(view):
                        continue
                    results = check.run(view, self.state)
                except Exception as exc:
                    self.registry.disable(check.id)
                    self.internal_error(f"check {check.id!r}", exc, disabled=True)
                    continue
                finally:
                    self._record_cost(check.id, time.perf_counter() - start)
                for finding in results:
                    try:
                        found.append(self.reporter.report(finding, view.framework))
                    except Exception as exc:
                        self.internal_error("reporter", exc)
        return found

    def internal_error(self, component: str, exc: BaseException, disabled: bool = False) -> None:
        """Log an internal DataGuard failure once per component."""
        if component in self._internal_errors:
            return
        self._internal_errors.add(component)
        suffix = "; it is disabled for the rest of the run" if disabled else ""
        logger.warning(
            "DataGuard internal error in %s%s. Training continues unaffected. (%s: %s)",
            component,
            suffix,
            type(exc).__name__,
            exc,
            exc_info=logger.isEnabledFor(logging.DEBUG),
        )

    def _within_budget(self, check_id: str) -> bool:
        # Checks slower than the budget run proportionally less often instead of stalling.
        cost = self._check_cost.get(check_id, 0.0)
        budget = self.policy.max_seconds_per_check
        self._check_calls[check_id] += 1
        if budget <= 0 or cost <= budget:
            return True
        stride = math.ceil(cost / budget)
        return self._check_calls[check_id] % stride == 0

    def _record_cost(self, check_id: str, seconds: float) -> None:
        prev = self._check_cost.get(check_id)
        self._check_cost[check_id] = seconds if prev is None else 0.8 * prev + 0.2 * seconds

    @property
    def findings(self) -> list[Finding]:
        """All findings so far, worst first. Waits briefly for queued inspections."""
        self.flush()
        return self.reporter.findings()

    def flush(self, timeout: float | None = 10.0) -> bool:
        """Wait for queued inspections to finish."""
        return self.sampler.flush(timeout)

    def summary(self, file: IO[str] | None = None, print_it: bool = True) -> str:
        """Print and return a table of all findings."""
        self.flush()
        return self.reporter.summary(file=file, print_it=print_it)

    def to_json(self, path: str | Path) -> Path:
        """Write all findings as JSON."""
        self.flush()
        return self.reporter.to_json(path)

    def to_html(self, path: str | Path) -> Path:
        """Write all findings as a self-contained HTML page."""
        self.flush()
        return self.reporter.to_html(path)

    def stats(self) -> dict[str, Any]:
        """Sampling counters and time spent per check."""
        return {**self.sampler.stats(), "check_seconds_ema": dict(self._check_cost)}

    def close(self) -> None:
        """Finish queued inspections and stop the background worker."""
        self.sampler.close()

    def __enter__(self) -> Session:
        global _current
        with _session_lock:
            self._previous = _current
            _current = self
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        global _current
        self.close()
        with _session_lock:
            _current = self._previous
            self._previous = None
        if self.summary_on_exit:
            self.summary()


_session_lock = threading.Lock()
_default: Session | None = None
_current: Session | None = None


def get_session() -> Session:
    """Return the innermost ``with``-block session, else the lazily created default one."""
    global _default
    with _session_lock:
        if _current is not None:
            return _current
        if _default is None:
            _default = Session(summary_on_exit=False)
        return _default


def reset_default_session() -> None:
    """Close and forget the default session; the next use creates a fresh one."""
    global _default
    with _session_lock:
        old, _default = _default, None
    if old is not None:
        old.close()


def configure(
    mode: str | None = None,
    rich: bool | None = None,
    checks: dict[str, dict[str, Any]] | None = None,
    disable: Iterable[str] = (),
    enable: Iterable[str] = (),
    **policy_options: Any,
) -> Session:
    """Change the settings of the default global session.

    Args:
        mode: ``"warn"``, ``"raise"`` or ``"silent"``.
        rich: Use rich for console output.
        checks: Per-check config to merge, e.g. ``{"labels": {"ignore_index": -1}}``.
        disable: Check ids to turn off.
        enable: Check ids to turn back on.
        **policy_options: :class:`SamplingPolicy` fields, e.g. ``every=10``.

    Returns:
        The default session.
    """
    unknown = set(policy_options) - _POLICY_FIELDS
    if unknown:
        raise TypeError(f"unknown configure option(s): {sorted(unknown)}")
    session = get_session()
    if mode is not None:
        session.reporter = _replace_mode(session.reporter, mode)
        if mode == "raise":
            policy_options.setdefault("async_", False)
    if rich is not None:
        session.reporter.rich = rich
    for check_id, options in (checks or {}).items():
        session.registry.configure(check_id, **options)
    for check_id in disable:
        session.registry.disable(check_id)
    for check_id in enable:
        session.registry.enable(check_id)
    if policy_options:
        session.sampler.close()
        session.policy = SamplingPolicy(**{**session.policy.__dict__, **policy_options})
        session.sampler = Sampler(session.policy)
    return session


def _replace_mode(old: Reporter, mode: str) -> Reporter:
    new = Reporter(mode=mode, rich=old.rich)
    new.store = old.store
    new.enabled = old.enabled
    return new
