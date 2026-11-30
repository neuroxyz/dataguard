"""Framework-neutral watcher shared by all loader wrappers.

A watcher counts steps and epochs (passes, for validation), decides which batches to inspect,
builds a :class:`BatchView` from the converted batch, and hands it to its session. It never
lets an internal failure escape: the only exception it raises is
:class:`~dataguard.core.report.DataGuardError` in ``mode="raise"``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np

from dataguard.core.batchview import SPLITS, BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.session import Session
from dataguard.core.spec import RoleInference, SpecError, infer_roles

logger = logging.getLogger("dataguard")


class Adapted(Protocol):
    """Structural type of :class:`dataguard.adapters.AdaptedBatch`."""

    leaves: list[tuple[str, np.ndarray[Any, Any]]]
    batch_size: int
    indices: np.ndarray[Any, Any]
    notes: list[tuple[str, str]]


AdapterFn = Callable[[Any, Callable[[int], np.ndarray[Any, Any]]], Adapted]


class Watcher:
    """Observes the batches of one loader on behalf of a session.

    Args:
        session: Session that receives the views.
        role: ``"train"``, ``"val"`` or ``"test"``.
        framework: Framework of the wrapped loader, used to pick fix snippets.
        adapter: Converts a batch to numpy leaves given an item chooser.
        spec: Optional role spec, see :mod:`dataguard.core.spec`.
        options: Watcher options passed to checks (``num_classes``, ``pad_id``...).
    """

    def __init__(
        self,
        session: Session,
        role: str,
        framework: str,
        adapter: AdapterFn,
        spec: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        if role not in SPLITS:
            raise ValueError(f"role must be one of {SPLITS}, got {role!r}")
        self.session = session
        self.role = role
        self.framework = framework
        self.adapter = adapter
        self.spec = dict(spec) if spec else None
        self.options = {k: v for k, v in (options or {}).items() if v is not None}
        self.epoch = -1
        self.step = 0
        self.step_in_epoch = 0
        self.disabled = False
        self.roles: RoleInference | None = None
        self._roles_key: tuple[str, ...] = ()
        self._batch_sizes: list[int] = []
        self._noted: set[str] = set()
        session.register_watcher(self)

    @property
    def passes(self) -> int:
        """Number of iterations started over the loader (epochs, or evaluation passes)."""
        return self.epoch + 1

    def start_epoch(self) -> None:
        """Mark the start of a fresh iteration over the loader."""
        if self.epoch >= 0 and self.step_in_epoch:
            self._record_epoch_size()
        self.epoch += 1
        self.step_in_epoch = 0

    def end_epoch(self) -> None:
        """Mark the end of an iteration that ran to completion."""
        self._record_epoch_size()

    def _record_epoch_size(self) -> None:
        if not self._batch_sizes:
            return
        items = self.step_in_epoch * float(np.mean(self._batch_sizes))
        sizes: dict[str, float] = self.session.state.get(("epoch_items",), dict)
        sizes[self.role] = max(sizes.get(self.role, 0.0), items)

    def observe(self, batch: Any) -> None:
        """Inspect ``batch`` if the sampling policy selects it. Never modifies the batch."""
        if self.epoch < 0:
            self.start_epoch()
        step, in_epoch = self.step, self.step_in_epoch
        self.step += 1
        self.step_in_epoch += 1
        if self.disabled:
            return
        # Validation is sampled by position within the pass so every pass inspects the same
        # batches, which is what lets checks compare passes.
        sample_at = step if self.role == "train" else in_epoch
        if not self.session.sampler.should_inspect(sample_at):
            return
        try:
            view = self._build_view(batch, step, in_epoch)
        except SpecError:
            if self.session.mode == "raise":
                raise
            return
        except Exception as exc:
            self.disabled = True
            self.session.internal_error(f"{self.framework} adapter", exc, disabled=True)
            return
        self.session.submit(view)
        self.session.reporter.raise_pending()

    def _build_view(self, batch: Any, step: int, in_epoch: int) -> BatchView:
        sampler = self.session.sampler
        # Validation passes are compared with each other, so they pick the same items each time.
        position = None if self.role == "train" else in_epoch

        def choose(n: int) -> np.ndarray[Any, Any]:
            return sampler.choose_items(n, position=position)

        adapted = self.adapter(batch, choose)
        if len(self._batch_sizes) < 1000:
            self._batch_sizes.append(adapted.batch_size)
        for path, note in adapted.notes:
            self._note(path, note, step)
        roles = self._roles_for(adapted.leaves, step)
        leaves = [
            Leaf(
                name=path,
                array=arr,
                role=roles.roles.get(path, "ignore"),
                framework=self.framework,
                layout=roles.layouts.get(path),
            )
            for path, arr in adapted.leaves
        ]
        return BatchView(
            leaves=leaves,
            batch_index=in_epoch,
            split=self.role,
            step=step,
            epoch=self.epoch,
            framework=self.framework,
            batch_size=adapted.batch_size,
            item_indices=adapted.indices,
            meta=dict(self.options),
        )

    def _roles_for(
        self, leaves: list[tuple[str, np.ndarray[Any, Any]]], step: int
    ) -> RoleInference:
        key = tuple(path for path, _ in leaves)
        if self.roles is not None and key == self._roles_key:
            return self.roles
        try:
            roles = infer_roles(leaves, spec=self.spec, log=self.session.reporter.enabled)
        except SpecError as exc:
            self._report_spec_error(exc, step)
            if self.session.mode == "raise":
                raise
            self.spec = None
            roles = infer_roles(leaves, log=self.session.reporter.enabled)
        self.roles, self._roles_key = roles, key
        return roles

    def _report_spec_error(self, exc: SpecError, step: int) -> None:
        self.session.reporter.report(
            Finding(
                check_id="spec",
                title="Invalid spec",
                severity="error",
                confidence=1.0,
                split=self.role,
                first_step=step,
                explanation=f"{exc} DataGuard falls back to inferring roles automatically.",
                fix={"any": "dg.watch(loader, spec={'image': '0', 'label': '1'})"},
                code="invalid_spec",
            ),
            self.framework,
        )

    def _note(self, path: str, note: str, step: int) -> None:
        if path in self._noted:
            return
        self._noted.add(path)
        self.session.reporter.report(
            Finding(
                check_id="adapter",
                title="Leaf not inspected",
                severity="info",
                confidence=1.0,
                split=self.role,
                first_step=step,
                explanation=f"Leaf {path!r} was skipped: {note}. Checks ignore this leaf.",
                leaf=path,
                code="skipped_leaf",
            ),
            self.framework,
        )
