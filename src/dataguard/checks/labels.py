"""The ``labels`` check: out-of-range ids, label dtype, one-hot rows, sorted or skewed batches."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import class_ids, fmt_pct
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIX_RANGE = {
    "torch": (
        "assert 0 <= y.min() and y.max() < num_classes\n"
        "# remap labels to 0..num_classes-1, or raise num_classes of the final layer"
    ),
    "tf": "tf.debugging.assert_less(y, num_classes); tf.debugging.assert_non_negative(y)",
    "jax": "assert int(y.min()) >= 0 and int(y.max()) < num_classes  # remap labels",
}
FIX_FLOAT = {
    "torch": "y = y.long()  # F.cross_entropy treats float targets as class probabilities",
    "tf": "y = tf.cast(y, tf.int64)  # use SparseCategoricalCrossentropy for class ids",
    "jax": "y = y.astype(jnp.int32)  # optax.softmax_cross_entropy_with_integer_labels",
}
FIX_ONE_HOT = {
    "torch": "y = F.one_hot(y, num_classes).float()  # each row must sum to 1",
    "tf": "y = tf.one_hot(y, num_classes)  # or pass multi_label=True for multi-label targets",
    "jax": "y = jax.nn.one_hot(y, num_classes)  # each row must sum to 1",
}
FIX_SHUFFLE = {
    "torch": "DataLoader(ds, batch_size=bs, shuffle=True)  # or DistributedSampler(shuffle=True)",
    "tf": "ds = ds.shuffle(buffer_size=len_or_10_000, reshuffle_each_iteration=True).batch(bs)",
    "jax": "perm = np.random.default_rng(epoch).permutation(n)  # iterate batches in perm order",
}


@register_check
class Labels(Check):
    """Checks label ranges and types, and whether training batches look sorted by class."""

    id = "labels"
    title = "Labels"
    description = (
        "Label bugs rarely crash. On GPUs an out-of-range class id can silently produce "
        "garbage loss values; integer-valued float labels change what some losses compute; "
        "one-hot rows that do not sum to 1 rescale the loss; and data sorted by class makes "
        "every batch push the model toward one class, so it oscillates instead of learning."
    )
    fixes: ClassVar[dict[str, str]] = FIX_SHUFFLE
    default_config: ClassVar[dict[str, Any]] = {
        "ignore_index": -100,
        "sorted_min_batches": 5,
        "single_class_logp": math.log(1e-6),
        "imbalance_batch_fraction": 0.9,
        "imbalance_global_fraction": 0.3,
        "multi_label": False,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Label leaves qualify."""
        return bool(view.labels())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Check every label leaf."""
        out: list[Finding] = []
        ignore = self.option(view, "ignore_index", -100)
        for leaf in view.labels():
            if leaf.array.size == 0:
                continue
            out.extend(self._range(view, state, leaf, ignore))
            out.extend(self._dtype(view, state, leaf))
            ids = class_ids(leaf, ignore)
            if ids is None or ids.size == 0 or leaf.array.ndim > 2:
                continue
            counts: dict[int, int] = state.get(("label_counts", view.split, leaf.name), dict)
            for c, n in zip(*np.unique(ids, return_counts=True), strict=True):
                counts[int(c)] = counts.get(int(c), 0) + int(n)
            if view.split == "train":
                out.extend(self._sorted(view, state, leaf, ids, counts))
            out.extend(self._imbalance(view, state, leaf, ids, counts))
        return out

    def _range(self, view: BatchView, state: StateStore, leaf: Leaf, ignore: Any) -> list[Finding]:
        if not (leaf.is_integer or leaf.array.ndim == 1):
            return []
        vals = np.asarray(leaf.array).reshape(-1)
        if not leaf.is_integer:
            vals = vals[np.isfinite(vals)]
            if vals.size == 0 or not np.all(vals == np.round(vals)):
                return []
        vals = vals.astype(np.int64)
        if ignore is not None:
            vals = vals[vals != int(ignore)]
        if vals.size == 0:
            return []
        num_classes = self.option(view, "num_classes")
        seen_max = state.get(("label_max", view.split, leaf.name), lambda: [-1])
        seen_max[0] = max(seen_max[0], int(vals.max()))
        bad = vals < 0
        if num_classes is not None:
            bad |= vals >= int(num_classes)
        if not bad.any():
            return []
        source = "given" if num_classes is not None else f"unknown; max label seen {seen_max[0]}"
        return [
            self.finding(
                view,
                title="Labels out of range",
                severity="error",
                leaf=leaf,
                code="label_out_of_range",
                confidence=1.0,
                evidence={
                    "leaf": leaf.name,
                    "min": int(vals.min()),
                    "max": int(vals.max()),
                    "num_classes": num_classes if num_classes is not None else -1,
                    "num_classes_source": source,
                    "fraction_bad": float(bad.mean()),
                    "ignore_index": ignore if ignore is not None else "none",
                },
                explanation=(
                    f"{fmt_pct(float(bad.mean()))} of labels in {leaf.name!r} fall outside "
                    f"0..{int(num_classes) - 1 if num_classes is not None else 'num_classes-1'}"
                    f" (seen {int(vals.min())}..{int(vals.max())}). Cross-entropy on such "
                    "labels can index out of bounds without an error on accelerators and "
                    "train on garbage loss values."
                ),
                fix=FIX_RANGE,
            )
        ]

    def _dtype(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        arr = np.asarray(leaf.array)
        out: list[Finding] = []
        if leaf.is_float and arr.ndim == 1:
            vals = arr[np.isfinite(arr)]
            integral = vals.size > 0 and bool(np.all(vals == np.round(vals)))
            few = integral and np.unique(vals).size <= max(50, int(np.sqrt(vals.size)))
            if self.confirm(state, view, f"float:{leaf.name}", bool(few)):
                out.append(
                    self.finding(
                        view,
                        title="Class labels are floats",
                        severity="info",
                        leaf=leaf,
                        code="float_class_labels",
                        confidence=0.6,
                        evidence={
                            "leaf": leaf.name,
                            "dtype": str(arr.dtype),
                            "distinct_values": int(np.unique(vals).size),
                        },
                        explanation=(
                            f"Labels {leaf.name!r} are {arr.dtype} but hold only whole "
                            "numbers. If these are class ids, convert them to integers: some "
                            "losses read float targets as probabilities or regression values."
                        ),
                        fix=FIX_FLOAT,
                    )
                )
        if leaf.is_float and arr.ndim == 2 and arr.shape[1] >= 2:
            if self.option(view, "multi_label", False) or not np.isfinite(arr).all():
                return out
            binary = bool(np.isin(arr, (0.0, 1.0)).all())
            sums = arr.sum(axis=1)
            off = np.abs(sums - 1) > 1e-3
            hit = binary and bool(off.any())
            if self.confirm(state, view, f"onehot:{leaf.name}", hit):
                out.append(
                    self.finding(
                        view,
                        title="One-hot label rows do not sum to 1",
                        severity="warning",
                        leaf=leaf,
                        code="one_hot_rows",
                        confidence=0.8,
                        evidence={
                            "leaf": leaf.name,
                            "fraction_rows_off": float(off.mean()),
                            "row_sum_min": float(sums.min()),
                            "row_sum_max": float(sums.max()),
                        },
                        explanation=(
                            f"{fmt_pct(float(off.mean()))} of one-hot rows in {leaf.name!r} "
                            "sum to something other than 1 (all-zero or several ones). With "
                            "softmax cross-entropy that rescales or zeroes the loss of those "
                            "items. If this is a multi-label task, pass multi_label=True."
                        ),
                        fix=FIX_ONE_HOT,
                    )
                )
        return out

    def _sorted(
        self,
        view: BatchView,
        state: StateStore,
        leaf: Leaf,
        ids: np.ndarray[Any, Any],
        counts: dict[int, int],
    ) -> list[Finding]:
        run: dict[str, Any] = state.get(("label_run", leaf.name), dict)
        if run.get("epoch") != view.epoch:
            run.clear()
            run.update(epoch=view.epoch, batches=0, classes=set(), last=None, sizes=[])
        diffs = np.diff(ids)
        # Direction of this batch and of the step from the previous batch: +1, -1 or 0.
        dirs = {int(np.sign(d)) for d in diffs if d != 0}
        if run["last"] is not None and ids[0] != run["last"]:
            dirs.add(1 if ids[0] > run["last"] else -1)
        if run.get("dir"):
            dirs.add(run["dir"])
        monotone = len(dirs) <= 1
        if not monotone:
            run.update(batches=0, classes=set(), last=None, sizes=[], dir=0)
            if len({int(np.sign(d)) for d in diffs if d != 0}) > 1:
                return []
            dirs = {int(np.sign(d)) for d in diffs if d != 0}
        run["dir"] = dirs.pop() if dirs else run.get("dir", 0)
        run["batches"] += 1
        run["classes"] |= {int(c) for c in np.unique(ids)}
        run["last"] = int(ids[-1])
        run["sizes"].append((int(ids[0]), len(ids)) if np.unique(ids).size == 1 else (-1, 0))
        if run["batches"] < self.config["sorted_min_batches"] or len(ids) < 2:
            return []
        if len(run["classes"]) < 2 and not self._single_class_unlikely(run["sizes"], counts):
            return []
        return [
            self.finding(
                view,
                title="Training data looks sorted by label",
                severity="warning",
                leaf=leaf,
                code="unshuffled",
                confidence=0.85,
                evidence={
                    "leaf": leaf.name,
                    "consecutive_sorted_batches": run["batches"],
                    "classes_in_run": sorted(run["classes"])[:10],
                },
                explanation=(
                    f"The last {run['batches']} inspected training batches are ordered by "
                    "label (one class after another). Training data looks sorted by label; did "
                    "you forget shuffle=True? Each stretch of batches pulls the model toward "
                    "one class, so it keeps forgetting the others."
                ),
                fix=FIX_SHUFFLE,
            )
        ]

    def _single_class_unlikely(self, sizes: list[tuple[int, int]], counts: dict[int, int]) -> bool:
        # A run of single-class batches is only evidence if shuffled data would rarely give it.
        total = sum(counts.values())
        if len(counts) < 2 or total == 0:
            return False
        logp = 0.0
        for cls, n in sizes:
            if cls < 0:
                return False
            p = counts.get(cls, 0) / total
            logp += n * math.log(max(p, 1e-12))
        return logp < float(self.config["single_class_logp"])

    def _imbalance(
        self,
        view: BatchView,
        state: StateStore,
        leaf: Leaf,
        ids: np.ndarray[Any, Any],
        counts: dict[int, int],
    ) -> list[Finding]:
        if len(ids) < 16 or len(counts) < 2:
            return []
        values, n = np.unique(ids, return_counts=True)
        top = int(values[np.argmax(n)])
        batch_frac = float(np.max(n) / len(ids))
        global_frac = counts.get(top, 0) / sum(counts.values())
        hit = (
            batch_frac >= self.config["imbalance_batch_fraction"]
            and global_frac <= self.config["imbalance_global_fraction"]
        )
        if not self.confirm(state, view, f"imbalance:{leaf.name}", hit):
            return []
        return [
            self.finding(
                view,
                title="Batches are dominated by one class",
                severity="info",
                leaf=leaf,
                code="batch_imbalance",
                confidence=0.6,
                evidence={
                    "leaf": leaf.name,
                    "class": top,
                    "batch_fraction": batch_frac,
                    "global_fraction": float(global_frac),
                },
                explanation=(
                    f"{fmt_pct(batch_frac)} of a batch is class {top}, which makes up only "
                    f"{fmt_pct(global_frac)} of labels overall. Batches much more skewed than "
                    "the data suggest ordering or sampling problems and give noisy gradients."
                ),
                fix=FIX_SHUFFLE,
            )
        ]
