"""The ``label_learnability`` check: labels that a simple probe cannot predict from inputs."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import class_ids, resolved_pad_id
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.fingerprint import downsample
from dataguard.core.stats import StateStore

FIXES = {
    "torch": (
        "x, y = next(iter(loader)); show_grid(x[:16], titles=y[:16])  # do labels match?\n"
        "# check that inputs and labels come from the same index / the same file order"
    ),
    "tf": (
        "for x, y in ds.take(1): show_grid(x[:16], titles=y[:16])  # do labels match?\n"
        "# check zip() order and that both sides use the same shuffle seed"
    ),
    "jax": "# Plot a few inputs with their labels and check the indexing that pairs them.",
}

_BOW_DIM = 1024
_PRIME = np.uint64(2654435761)


class _Buffer:
    """Reservoir of probe features and labels."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.x: np.ndarray[Any, Any] | None = None
        self.y = np.zeros(capacity, np.int64)
        self.size = 0
        self.seen = 0
        self.rng = np.random.default_rng(seed)
        self.batches = 0
        self.probed = False

    def add(self, feats: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> None:
        if self.x is None or self.x.shape[1] != feats.shape[1]:
            self.x = np.zeros((self.capacity, feats.shape[1]), np.float32)
            self.size = self.seen = 0
        for f, lab in zip(feats, labels, strict=True):
            self.seen += 1
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(self.rng.integers(0, self.seen))
                if slot >= self.capacity:
                    continue
            self.x[slot] = f
            self.y[slot] = lab


def features(leaf: Leaf, pad_id: int | None) -> np.ndarray[Any, Any] | None:
    """Cheap per-item features: 8x8 thumbnails, hashed bag of tokens, or raw tabular values."""
    arr = np.asarray(leaf.array)
    if leaf.role == "image":
        return np.stack([downsample(item, leaf.layout).reshape(-1) for item in arr])
    if leaf.role == "tokens" and arr.ndim == 2:
        ids = arr.astype(np.int64)
        valid = ids != pad_id if pad_id is not None else np.ones(ids.shape, bool)
        buckets = (ids.astype(np.uint64) * _PRIME % np.uint64(_BOW_DIM)).astype(np.int64)
        out = np.zeros((len(ids), _BOW_DIM), np.float32)
        rows = np.repeat(np.arange(len(ids)), ids.shape[1]).reshape(ids.shape)
        np.add.at(out, (rows[valid], buckets[valid]), 1.0)
        return np.log1p(out)
    if leaf.role == "tabular" and arr.ndim == 2:
        return arr[:, :256].astype(np.float32)
    return None


def ridge_accuracy(
    x_tr: np.ndarray[Any, Any],
    y_tr: np.ndarray[Any, Any],
    x_te: np.ndarray[Any, Any],
    y_te: np.ndarray[Any, Any],
    n_classes: int,
    lam: float,
) -> float:
    """Held-out accuracy of a closed-form ridge classifier on one-hot targets."""
    targets = np.eye(n_classes, dtype=np.float64)[y_tr]
    xtx = x_tr.T @ x_tr
    w = np.linalg.solve(xtx + lam * np.eye(xtx.shape[0]), x_tr.T @ targets)
    return float(np.mean((x_te @ w).argmax(axis=1) == y_te))


@register_check
class LabelLearnability(Check):
    """Fits a linear probe on stored features and compares it with a permuted-label probe."""

    id = "label_learnability"
    title = "Labels are learnable from inputs"
    description = (
        "If labels were permuted once relative to the inputs (a sorted file list paired with "
        "an unsorted label list, an off-by-one in an index), every epoch shows the same wrong "
        "pairs, so label_consistency cannot see it. DataGuard periodically fits a cheap linear "
        "probe on small features of the inspected training items and compares its held-out "
        "accuracy with the same probe trained on shuffled labels. Labels that are no more "
        "predictable than shuffled ones point to a misalignment. Hard tasks can also look "
        "unlearnable to a linear probe, so this is a hint to inspect, not proof."
    )
    fixes: ClassVar[dict[str, str]] = FIXES
    default_config: ClassVar[dict[str, Any]] = {
        "every_batches": 25,
        "min_items": 2000,
        "buffer_items": 4000,
        "margin": 0.03,
        "ridge_lambda": 10.0,
        "max_classes": 200,
        "permutations": 2,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Training views with an input and a classification label qualify."""
        return view.split == "train" and view.primary_input() is not None and bool(view.labels())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Store this batch's features and periodically run the probe."""
        leaf = view.primary_input()
        ids = class_ids(view.labels()[0], self.option(view, "ignore_index", -100))
        if leaf is None or ids is None or len(ids) != len(leaf.array) or len(ids) == 0:
            return []
        feats = features(leaf, resolved_pad_id(view, leaf))
        if feats is None:
            return []
        cfg = self.config
        cap = min(
            int(cfg["buffer_items"]), max(500, state.budget_bytes(0.1) // (4 * feats.shape[1]))
        )
        buf: _Buffer = state.get(("probe", leaf.name), lambda: _Buffer(cap))
        buf.add(np.nan_to_num(feats), ids)
        buf.batches += 1
        if buf.size < int(cfg["min_items"]):
            return []
        # Probe as soon as enough items exist, then every ``every_batches`` inspected batches.
        if buf.probed and buf.batches % int(cfg["every_batches"]):
            return []
        buf.probed = True
        return self._probe(view, leaf, buf)

    def _probe(self, view: BatchView, leaf: Leaf, buf: _Buffer) -> list[Finding]:
        assert buf.x is not None
        cfg = self.config
        x, y = buf.x[: buf.size].astype(np.float64), buf.y[: buf.size]
        classes, y = np.unique(y, return_inverse=True)
        k = len(classes)
        if k < 2 or k > cfg["max_classes"]:
            return []
        rng = np.random.default_rng(0)
        order = rng.permutation(len(y))
        cut = int(0.75 * len(y))
        tr, te = order[:cut], order[cut:]
        mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0) + 1e-6
        xs = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
        lam = float(cfg["ridge_lambda"])
        acc = ridge_accuracy(xs[tr], y[tr], xs[te], y[te], k, lam)
        perm_acc = float(
            np.mean(
                [
                    ridge_accuracy(xs[tr], rng.permutation(y[tr]), xs[te], y[te], k, lam)
                    for _ in range(int(cfg["permutations"]))
                ]
            )
        )
        chance = float(np.max(np.bincount(y[te], minlength=k)) / len(te))
        gap = acc - perm_acc
        # With a dominant class every probe sits near the majority rate, so the achievable gap
        # shrinks with the headroom above chance.
        margin = float(cfg["margin"]) * min(1.0, (1.0 - chance) / 0.5)
        if gap >= margin or chance > 0.95:
            return []
        confidence = float(np.clip(0.3 + (margin - gap) * 4, 0.2, 0.6))
        return [
            self.finding(
                view,
                title="Labels look unlearnable from the inputs",
                severity="warning",
                leaf=view.labels()[0],
                code="labels_unlearnable",
                confidence=confidence,
                evidence={
                    "items": int(buf.size),
                    "probe_accuracy": acc,
                    "margin": margin,
                    "permuted_label_accuracy": perm_acc,
                    "majority_chance": chance,
                    "classes": k,
                },
                explanation=(
                    f"A simple probe predicts these labels from the inputs no better than from "
                    f"shuffled labels ({acc:.1%} vs {perm_acc:.1%}; majority class "
                    f"{chance:.1%}), which happens when inputs and labels are misaligned. Hard "
                    "tasks can also look unlearnable to a linear probe, so treat this as a hint "
                    "to inspect a few labeled examples, not as proof."
                ),
                fix=FIXES,
            )
        ]
