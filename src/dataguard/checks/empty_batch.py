"""The ``empty_batch`` check: batches that contain no items."""

from __future__ import annotations

from typing import ClassVar

from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore


@register_check
class EmptyBatch(Check):
    """Reports batches whose leading dimension is zero."""

    id = "empty_batch"
    title = "Empty batch"
    description = (
        "A batch with zero items usually comes from a filter that removes everything, a "
        "sampler with no indices, or a final partial batch of size zero. The training step "
        "still runs, so the loss can become NaN (mean over zero items) or the step is silently "
        "wasted."
    )
    fixes: ClassVar[dict[str, str]] = {
        "torch": "DataLoader(ds, batch_size=bs, drop_last=True)  # and check len(ds) > 0",
        "tf": "ds = ds.filter(lambda x, y: tf.shape(y)[0] > 0)  # or check the filter",
        "jax": "batches = (b for b in batches if len(jax.tree_util.tree_leaves(b)[0]))",
    }

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Report the batch when it has no items."""
        if view.batch_size > 0 or not view.leaves:
            return []
        return [
            self.finding(
                view,
                title=self.title,
                severity="warning",
                explanation=(
                    "The loader yielded a batch with zero items. Training on an empty batch "
                    "wastes a step and can turn the loss into NaN when it is averaged over zero "
                    "items."
                ),
                fix=self.fixes,
                evidence={"batch_size": 0, "leaves": len(view.leaves)},
                confidence=1.0,
                code="empty_batch",
            )
        ]
