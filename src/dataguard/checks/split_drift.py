"""The ``split_drift`` check: validation preprocessed differently from training."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import (
    class_ids,
    edge_runs,
    item_channel_means,
    pixel_values,
    resolved_pad_id,
)
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import RunningStats, StateStore

FIX_NORM = {
    "torch": (
        "normalize = transforms.Normalize(mean, std)  # one object, used by BOTH pipelines\n"
        "train_tf = Compose([..., ToTensor(), normalize]); val_tf = Compose([..., ToTensor(), "
        "normalize])"
    ),
    "tf": "def preprocess(x): return (tf.cast(x, tf.float32) / 255 - mean) / std  # train & val",
    "jax": "def preprocess(x): return (x / 255.0 - mean) / std  # call it for train AND eval",
}
FIX_BGR = {
    "torch": "img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)  # in the val loader too",
    "tf": "x = tf.reverse(x, axis=[-1])  # make train and val agree on RGB",
    "jax": "x = x[..., ::-1]  # make train and val agree on RGB",
}
FIX_TOKENS = {
    "torch": "tokenizer(texts, padding='max_length', truncation=True, max_length=L)  # both",
    "tf": "tokenizer(texts, padding='max_length', truncation=True, max_length=L)  # both",
    "jax": "tokenizer(texts, padding='max_length', truncation=True, max_length=L)  # both",
}
FIX_LABELS = {
    "torch": "# Build one label-to-index mapping and use it for every split.",
    "tf": "# Build one StringLookup / label mapping and use it for every split.",
    "jax": "# Build one label-to-index mapping and use it for every split.",
}

_MAX_PIXELS = 8192
_MAX_ITEMS = 5000


class _Split:
    def __init__(self) -> None:
        self.item = RunningStats()
        self.pixel = RunningStats()
        self.lengths = RunningStats()
        self.sides = [0, 0]
        self.classes: set[int] = set()
        self.label_items = 0
        self.item_rows: list[np.ndarray[Any, Any]] = []
        self.kept = 0

    def keep(self, rows: np.ndarray[Any, Any]) -> None:
        """Keep up to ``_MAX_ITEMS`` per-item channel means for correlation tests."""
        room = _MAX_ITEMS - self.kept
        if room > 0:
            take = rows[np.isfinite(rows).all(axis=1)][:room]
            self.item_rows.append(take)
            self.kept += len(take)

    def channel_corr(self) -> tuple[np.ndarray[Any, Any], int]:
        """Correlation of channel pairs (0,1) and (1,2) across items, and the item count."""
        rows = np.concatenate(self.item_rows) if self.item_rows else np.zeros((0, 3))
        if len(rows) < 3 or rows.shape[1] != 3:
            return np.zeros(2), 0
        c = np.corrcoef(rows.T)
        return np.array([c[0, 1], c[1, 2]]), len(rows)


@register_check
class SplitDrift(Check):
    """Compares running statistics of validation/test leaves with the training ones."""

    id = "split_drift"
    title = "Train/validation preprocessing drift"
    description = (
        "Training and validation must be preprocessed identically. A validation pipeline "
        "that forgets to normalize, loads images as BGR, uses a different tokenizer setting "
        "or maps classes differently makes validation scores meaningless: a good model looks "
        "bad, so you tune the wrong things. DataGuard compares per-channel statistics, value "
        "ranges, token lengths, padding side and label sets between splits."
    )
    fixes: ClassVar[dict[str, str]] = FIX_NORM
    default_config: ClassVar[dict[str, Any]] = {
        "min_items": 200,
        "z_threshold": 3.0,
        "abs_threshold": 0.1,
        "std_ratio": 1.5,
        "range_ratio": 10.0,
        "bgr_z": 5.0,
        "bgr_improvement": 3.0,
        "length_ratio": 0.2,
        "min_label_items": 1000,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Views with image, tabular, token or label leaves qualify."""
        return bool(view.images() or view.tabular() or view.tokens() or view.labels())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Update this split's statistics; compare with training for val/test."""
        out: list[Finding] = []
        for leaf in view.images() + view.tabular():
            if leaf.is_float and leaf.array.size:
                out.extend(self._values(view, state, leaf))
        for leaf in view.tokens():
            if leaf.is_integer and leaf.array.ndim == 2 and leaf.array.size:
                out.extend(self._tokens(view, state, leaf))
        for leaf in view.labels():
            out.extend(self._labels(view, state, leaf))
        return out

    def _pair(self, view: BatchView, state: StateStore, leaf: Leaf) -> tuple[_Split, _Split | None]:
        own: _Split = state.get(("drift", view.split, leaf.name), _Split)
        train = state.get(("drift", "train", leaf.name), _Split) if view.split != "train" else None
        return own, train

    def _values(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        own, train = self._pair(view, state, leaf)
        if leaf.role == "image":
            means = item_channel_means(leaf)
            px = pixel_values(leaf)
        else:
            means = np.asarray(leaf.array, np.float64).reshape(len(leaf.array), -1)
            px = means
        own.item.update(means)
        if leaf.role == "image" and means.ndim == 2 and means.shape[1] == 3:
            own.keep(means)
        if len(px) > _MAX_PIXELS:
            px = px[np.random.default_rng(view.step).choice(len(px), _MAX_PIXELS, replace=False)]
        own.pixel.update(px)
        n = int(self.config["min_items"])
        if train is None or train.item.n < n or own.item.n < n:
            return []
        if train.item.mean.shape != own.item.mean.shape:
            return []
        return self._compare_values(view, state, leaf, own, train)

    def _compare_values(
        self, view: BatchView, state: StateStore, leaf: Leaf, val: _Split, train: _Split
    ) -> list[Finding]:
        cfg = self.config
        t_span = float(np.max(train.pixel.max - train.pixel.min))
        v_span = float(np.max(val.pixel.max - val.pixel.min))
        ratio = max(t_span, v_span) / max(min(t_span, v_span), 1e-9)
        evidence = {
            "split": view.split,
            "leaf": leaf.name,
            "train_range": [float(train.pixel.min.min()), float(train.pixel.max.max())],
            f"{view.split}_range": [float(val.pixel.min.min()), float(val.pixel.max.max())],
            "train_channel_mean": train.item.mean.round(4),
            f"{view.split}_channel_mean": val.item.mean.round(4),
        }
        if self.confirm(state, view, f"range:{leaf.name}", ratio > cfg["range_ratio"]):
            return [
                self.finding(
                    view,
                    title=f"Value range differs between train and {view.split}",
                    severity="error",
                    leaf=leaf,
                    code="value_range",
                    confidence=0.95,
                    evidence={**evidence, "span_ratio": ratio},
                    explanation=(
                        f"Training values of {leaf.name!r} span {t_span:.3g} while "
                        f"{view.split} values span {v_span:.3g}. One pipeline scales or "
                        "normalizes and the other does not, so the model sees "
                        f"{view.split} inputs on a scale it never trained on and the scores "
                        "are meaningless."
                    ),
                    fix=FIX_NORM,
                )
            ]
        se = np.sqrt(train.item.stderr**2 + val.item.stderr**2)
        diff = np.abs(val.item.mean - train.item.mean)
        z = diff / np.maximum(se, 1e-12)
        if leaf.role == "image" and len(z) == 3:
            z_rev = np.abs(val.item.mean[::-1] - train.item.mean) / np.maximum(se[::-1], 1e-12)
            # Means only reveal a swap on raw pixels; per-channel normalization applied after
            # the swap hides it. Cross-channel correlations survive per-channel scaling, and a
            # BGR swap exchanges corr(R, G) with corr(G, B).
            by_means = float(z.max()) > cfg["bgr_z"] and float(z_rev.max()) * cfg[
                "bgr_improvement"
            ] < float(z.max())
            by_corr, corr_ev = self._corr_swap(train, val)
            bgr = by_means or by_corr
            if self.confirm(state, view, f"bgr:{leaf.name}", bgr):
                return [
                    self.finding(
                        view,
                        title=f"Channel order differs between train and {view.split}",
                        severity="error",
                        leaf=leaf,
                        code="channel_order",
                        confidence=0.9,
                        evidence={
                            **evidence,
                            "z_identity": float(z.max()),
                            "z_reversed": float(z_rev.max()),
                            **corr_ev,
                        },
                        explanation=(
                            f"The {view.split} channel means match training far better after "
                            "reversing the channels, so channel order differs between train and "
                            f"{view.split} (RGB vs BGR). The model sees swapped colors at "
                            "evaluation time, which lowers scores for no real reason."
                        ),
                        fix=FIX_BGR,
                    )
                ]
        t_std, v_std = train.pixel.std, val.pixel.std
        std_ratio = float(
            np.max(np.maximum(t_std, v_std) / np.maximum(np.minimum(t_std, v_std), 1e-9))
        )
        shifted = bool(((z > cfg["z_threshold"]) & (diff > cfg["abs_threshold"])).any())
        scaled = std_ratio > cfg["std_ratio"]
        if self.confirm(state, view, f"norm:{leaf.name}", shifted or scaled):
            return [
                self.finding(
                    view,
                    title=f"{view.split} uses different normalization than training",
                    severity="warning",
                    leaf=leaf,
                    code="normalization_differs",
                    confidence=0.8,
                    evidence={
                        **evidence,
                        "max_z": float(z.max()),
                        "max_abs_diff": float(diff.max()),
                        "std_ratio": std_ratio,
                    },
                    explanation=(
                        f"The {view.split} statistics of {leaf.name!r} differ from training "
                        f"(largest mean shift {float(diff.max()):.3g}, {float(z.max()):.1f} "
                        f"standard errors; std ratio {std_ratio:.2f}). Validation uses different "
                        "normalization than training, so its scores do not reflect the model."
                    ),
                    fix=FIX_NORM,
                )
            ]
        return []

    def _corr_swap(self, train: _Split, val: _Split) -> tuple[bool, dict[str, Any]]:
        (t, n_t), (v, n_v) = train.channel_corr(), val.channel_corr()
        if n_t < self.config["min_items"] or n_v < self.config["min_items"]:
            return False, {}
        zt = np.arctanh(np.clip(t, -0.999, 0.999))
        zv = np.arctanh(np.clip(v, -0.999, 0.999))
        se = np.sqrt(1 / (n_t - 3) + 1 / (n_v - 3))
        z_id = float(np.max(np.abs(zv - zt)) / se)
        z_rev = float(np.max(np.abs(zv - zt[::-1])) / se)
        hit = z_id > self.config["bgr_z"] and z_rev * self.config["bgr_improvement"] < z_id
        return hit, {"corr_z_identity": z_id, "corr_z_reversed": z_rev}

    def _tokens(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        own, train = self._pair(view, state, leaf)
        ids = np.asarray(leaf.array).astype(np.int64)
        pad = resolved_pad_id(view, leaf)
        if pad is None:
            return []
        lengths = (ids != pad).sum(axis=1)
        own.lengths.update(lengths.astype(np.float64))
        lead, trail = edge_runs(ids, pad)
        own.sides[0] += int(np.sum((lead > 0) & (trail == 0)))
        own.sides[1] += int(np.sum((trail > 0) & (lead == 0)))
        n = int(self.config["min_items"])
        if train is None or train.lengths.n < n or own.lengths.n < n:
            return []
        out: list[Finding] = []
        t, v = float(train.lengths.mean[0]), float(own.lengths.mean[0])
        se = float(np.sqrt(train.lengths.stderr[0] ** 2 + own.lengths.stderr[0] ** 2))
        rel = abs(v - t) / max(t, 1e-9)
        hit = rel > self.config["length_ratio"] and abs(v - t) / max(se, 1e-12) > 5
        if self.confirm(state, view, f"len:{leaf.name}", hit):
            out.append(
                self.finding(
                    view,
                    title=f"Token lengths differ between train and {view.split}",
                    severity="warning",
                    leaf=leaf,
                    code="token_length",
                    confidence=0.7,
                    evidence={"train_mean_length": t, f"{view.split}_mean_length": v},
                    explanation=(
                        f"{view.split} sequences average {v:.1f} tokens versus {t:.1f} in "
                        "training. "
                        "Different truncation or max_length settings change what the model sees "
                        "at evaluation time."
                    ),
                    fix=FIX_TOKENS,
                )
            )
        t_side = _side(train.sides)
        v_side = _side(own.sides)
        if self.confirm(
            state, view, f"side:{leaf.name}", None not in (t_side, v_side) and t_side != v_side
        ):
            out.append(
                self.finding(
                    view,
                    title=f"Padding side differs between train and {view.split}",
                    severity="warning",
                    leaf=leaf,
                    code="pad_side",
                    confidence=0.85,
                    evidence={"train_side": str(t_side), f"{view.split}_side": str(v_side)},
                    explanation=(
                        f"Training is {t_side}-padded but {view.split} is {v_side}-padded. "
                        "Positions and last-token pooling then mean different things at "
                        "evaluation time than during training."
                    ),
                    fix=FIX_TOKENS,
                )
            )
        return out

    def _labels(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        ids = class_ids(leaf, self.option(view, "ignore_index", -100))
        if ids is None or ids.size == 0:
            return []
        own, train = self._pair(view, state, leaf)
        own.classes |= {int(c) for c in np.unique(ids)}
        own.label_items += int(ids.size)
        if train is None or train.label_items < self.config["min_label_items"]:
            return []
        unseen = sorted(own.classes - train.classes)
        if not unseen:
            return []
        return [
            self.finding(
                view,
                title=f"{view.split} has classes never seen in training",
                severity="info",
                leaf=leaf,
                code="unseen_classes",
                confidence=0.7,
                evidence={
                    "unseen_classes": unseen[:10],
                    "count": len(unseen),
                    "train_items": train.label_items,
                },
                explanation=(
                    f"{len(unseen)} class id(s) in {view.split} ({unseen[:5]}) never appeared in "
                    f"{train.label_items} inspected training labels. Either the label mappings "
                    "differ between splits or the split is not stratified."
                ),
                fix=FIX_LABELS,
            )
        ]


def _side(sides: list[int]) -> str | None:
    left, right = sides
    if left + right < 10:
        return None
    if left > 4 * right:
        return "left"
    if right > 4 * left:
        return "right"
    return None
