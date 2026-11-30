"""The ``nonfinite`` check: NaN or Inf values in floating-point leaves."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIXES = {
    "torch": (
        "bad = ~torch.isfinite(x).flatten(1).all(1)\n"
        "print('rows with NaN/Inf:', bad.nonzero().flatten())  # repair them at the source"
    ),
    "tf": (
        "ds = ds.filter(lambda x, y: tf.reduce_all(tf.math.is_finite(x)))\n"
        "# better: fix the rows upstream; tf.debugging.check_numerics(x, 'input') to locate"
    ),
    "jax": (
        "bad = ~jnp.isfinite(x).reshape(len(x), -1).all(1)\n"
        "# repair the rows upstream; jax.config.update('jax_debug_nans', True) to locate"
    ),
}


@register_check
class NonFinite(Check):
    """Reports NaN or Inf values in any floating-point leaf."""

    id = "nonfinite"
    title = "Non-finite values in batch"
    description = (
        "A single NaN or Inf in an input propagates through every layer it touches. The "
        "loss becomes NaN, gradients become NaN and the weights are destroyed in one "
        "optimizer step; with gradient scaling or clipping the step may instead be skipped "
        "silently, so the run continues while learning nothing from those batches. Typical "
        "sources are division by zero in normalization (std of 0), log of 0, corrupt files "
        "and missing values in tabular data."
    )
    fixes: ClassVar[dict[str, str]] = FIXES

    def applies_to(self, view: BatchView) -> bool:
        """Any float leaf qualifies."""
        return any(leaf.is_float for leaf in view.leaves)

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Report each float leaf containing NaN or Inf."""
        out = []
        for leaf in view.leaves:
            if not leaf.is_float or leaf.array.size == 0:
                continue
            arr = leaf.array
            bad = ~np.isfinite(arr)
            if not bad.any():
                continue
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(bad.sum()) - n_nan
            items = int(bad.reshape(len(arr), -1).any(axis=1).sum()) if arr.ndim else 1
            frac = float(bad.mean())
            out.append(
                self.finding(
                    view,
                    title="NaN or Inf values in input",
                    severity="error",
                    confidence=1.0,
                    leaf=leaf,
                    code="nonfinite",
                    evidence={
                        "leaf": leaf.name,
                        "nonfinite_fraction": frac,
                        "nan_count": n_nan,
                        "inf_count": n_inf,
                        "items_affected": items,
                        "items_inspected": len(arr) if arr.ndim else 1,
                        "first_step": view.step,
                    },
                    explanation=(
                        f"Leaf {leaf.name!r} contains NaN or Inf values ({frac:.2%} of values, "
                        f"in {items} inspected item(s)). One non-finite input turns the loss "
                        "and gradients into NaN and can wipe out the weights in a single step, "
                        "or make mixed-precision training skip steps without telling you."
                    ),
                    fix=FIXES,
                )
            )
        return out
