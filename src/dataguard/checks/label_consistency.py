"""The ``label_consistency`` check: the same input seen with different labels across epochs."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import item_hashes, resolved_pad_id
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView
from dataguard.core.finding import Finding
from dataguard.core.fingerprint import FingerprintStore, exact_hash
from dataguard.core.stats import StateStore

FIXES = {
    "torch": (
        "# Keep inputs and labels in one Dataset and index both with the same i:\n"
        "def __getitem__(self, i): return self.x[i], self.y[i]  # never shuffle y separately"
    ),
    "tf": (
        "ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(n)  # shuffle pairs together\n"
        "# not: zip(x_ds.shuffle(n), y_ds.shuffle(n))"
    ),
    "jax": "perm = rng.permutation(n); x, y = x[perm], y[perm]  # one permutation for both",
}


@register_check
class LabelConsistency(Check):
    """Remembers which label each input had and reports inputs whose label changes."""

    id = "label_consistency"
    title = "Inputs and labels stay paired"
    description = (
        "When inputs and labels are shuffled separately (two shuffled datasets zipped, a "
        "label array permuted on its own, an index bug in __getitem__), every epoch pairs "
        "inputs with different labels. The model can only learn the label frequencies, and "
        "the loss plateaus without any error. DataGuard detects this when the same input "
        "comes back in a later epoch with a different label. Inputs that change every epoch "
        "(random augmentation) cannot be tracked this way; label_learnability covers that."
    )
    fixes: ClassVar[dict[str, str]] = FIXES
    default_config: ClassVar[dict[str, Any]] = {
        "min_conflicts": 3,
        "min_conflict_rate": 0.2,
        "soft_labels": False,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Views with an input and a label qualify."""
        return view.primary_input() is not None and bool(view.labels())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Compare this batch's labels with those recorded for the same inputs."""
        leaf = view.primary_input()
        label = view.labels()[0]
        if leaf is None or len(label.array) != len(leaf.array) or len(leaf.array) == 0:
            return []
        soft = bool(self.option(view, "soft_labels", False))
        labels = np.asarray(label.array)
        if soft and labels.ndim == 2 and label.is_float:
            # Mixup/cutmix rows legitimately differ between epochs for the same base image.
            return []
        cap = max(1000, state.budget_bytes(0.05) // 130)
        store: FingerprintStore = state.get(
            ("label_pairs", view.split, leaf.name), lambda: FingerprintStore(min(200_000, cap))
        )
        counts = state.get(("label_pair_counts", view.split), lambda: [0, 0])
        for key, lab in zip(item_hashes(leaf, resolved_pad_id(view, leaf)), labels, strict=True):
            lab_hash = exact_hash(np.asarray(lab))
            prev = store.add(key, view.split, view.step, epoch=view.epoch, value=lab_hash)
            if prev is None or prev.epoch == view.epoch:
                continue
            counts[1] += 1
            if prev.value != lab_hash:
                counts[0] += 1
        conflicts, repeats = counts
        if conflicts < self.config["min_conflicts"] or conflicts < self.config[
            "min_conflict_rate"
        ] * max(repeats, 1):
            return []
        rate = conflicts / max(repeats, 1)
        return [
            self.finding(
                view,
                title="Inputs and labels are misaligned",
                severity="error",
                leaf=label,
                code="label_changed",
                confidence=min(0.99, 0.6 + rate / 2),
                evidence={
                    "split": view.split,
                    "repeated_inputs": repeats,
                    "label_changed": conflicts,
                    "change_rate": rate,
                },
                explanation=(
                    f"{rate:.0%} of {view.split} inputs seen again in a later epoch came with a "
                    "different label: inputs and labels are misaligned (labels shuffled "
                    "separately from inputs?). The model cannot learn a mapping that changes "
                    "every epoch. If labels are legitimately soft (mixup/cutmix), pass "
                    "soft_labels=True."
                ),
                fix=FIXES,
            )
        ]
