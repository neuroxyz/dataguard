"""The ``split_overlap`` check: validation or test items that also appear in training."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import item_hashes, resolved_pad_id, wilson
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.fingerprint import (
    FingerprintStore,
    MinHashIndex,
    PhashIndex,
    image_phash,
    thumbnail,
    token_minhash,
)
from dataguard.core.stats import StateStore

FIXES = {
    "torch": (
        "train_idx, val_idx = train_test_split(unique_ids, test_size=0.1)  # split by id\n"
        "# deduplicate before splitting, and split by source (patient, user, video), not row"
    ),
    "tf": (
        "# Deduplicate before splitting and split by source id, e.g.\n"
        "ds_val = ds.filter(lambda x, y, sid: in_val_ids(sid))"
    ),
    "jax": "# Deduplicate before splitting and split by source id, never by row index.",
}

_EXACT_BYTES = 130
_PHASH_BYTES = 160
_MINHASH_BYTES = 1350


class _SplitState:
    """Fingerprints and counters of one split."""

    def __init__(self, state: StateStore, seed: int) -> None:
        def cap(fraction: float, per_entry: int) -> int:
            return max(1000, state.budget_bytes(fraction) // per_entry)

        self.exact = FingerprintStore(min(200_000, cap(0.08, _EXACT_BYTES)), seed)
        self.phash = PhashIndex(min(50_000, cap(0.03, _PHASH_BYTES)), seed, thumbnails=True)
        self.minhash = MinHashIndex(min(20_000, cap(0.05, _MINHASH_BYTES)), seed=seed)
        self.checked = 0
        self.matched: set[int] = set()
        self.near: set[int] = set()
        self.examples: list[dict[str, Any]] = []


@register_check
class SplitOverlap(Check):
    """Fingerprints inspected items and looks for the same items in other splits."""

    id = "split_overlap"
    title = "Train/validation overlap"
    description = (
        "Items that appear in both training and validation make validation scores "
        "optimistic: the model is graded on examples it memorized. Exact copies come from "
        "splitting after augmentation or concatenating sources twice; near copies come from "
        "re-encoded images, crops, or the same text with different whitespace. Only a sample "
        "of items is inspected, so the overlap rate is reported as an estimate with a "
        "confidence interval."
    )
    fixes: ClassVar[dict[str, str]] = FIXES
    default_config: ClassVar[dict[str, Any]] = {
        "min_matches": 3,
        "min_rate": 0.01,
        "near_min_rate": 0.02,
        "phash_distance": 4,
        "thumbnail_tolerance": 0.35,
        "minhash_threshold": 0.9,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Views with an image, token or tabular input qualify."""
        return view.primary_input() is not None and view.num_items > 0

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Fingerprint this batch's items and compare them with the other splits."""
        leaf = view.primary_input()
        if leaf is None or leaf.array.ndim == 0:
            return []
        splits: dict[str, _SplitState] = state.get(("overlap", leaf.name), dict)
        own = splits.setdefault(view.split, _SplitState(state, len(splits)))
        others = ["val", "test"] if view.split == "train" else ["train"]
        pad = resolved_pad_id(view, leaf)
        hashes = item_hashes(leaf, pad)
        indices = view.item_indices if view.item_indices is not None else np.arange(len(hashes))
        for i, key in enumerate(hashes):
            # Repeats are still looked up exactly (cheap), because the other split may have
            # been seen only since this item was first stored.
            is_new = key not in own.exact
            if is_new:
                own.exact.add(key, view.split, view.step, int(indices[i]), view.epoch)
                if view.split != "train":
                    own.checked += 1
            near_item = self._near_item(leaf, i, pad) if is_new else None
            for name in others:
                other = splits.get(name)
                if other is None:
                    continue
                val_side = own if view.split != "train" else other
                if other.exact.lookup(key) is not None:
                    val_side.matched.add(key)
                    val_side.near.discard(key)
                    continue
                hit = self._near_lookup(other, leaf, near_item)
                if hit is None:
                    continue
                # Count the validation item, whichever side is being processed: a stored
                # record carries the exact hash of the item it describes in ``value``.
                val_key = key if view.split != "train" else hit.value
                if val_key not in val_side.near and val_key not in val_side.matched:
                    val_side.near.add(val_key)
                    if len(val_side.examples) < 5:
                        val_side.examples.append(
                            {
                                "a": [view.split, view.step, int(indices[i])],
                                "b": [hit.split, hit.step, hit.index],
                            }
                        )
            if is_new:
                self._near_add(own, leaf, near_item, view, int(indices[i]), key)
        return self._report(view, state, leaf, splits)

    def _near_item(self, leaf: Leaf, i: int, pad: int | None) -> Any:
        item = leaf.array[i]
        if leaf.role == "image":
            return image_phash(item, leaf.layout), thumbnail(item, leaf.layout)
        if leaf.role == "tokens":
            return token_minhash(np.asarray(item), pad_id=pad)
        return None

    def _near_lookup(self, other: _SplitState, leaf: Leaf, near_item: Any) -> Any:
        if near_item is None:
            return None
        if leaf.role == "image":
            phash, thumb = near_item
            for _, slot in other.phash.query_slots(phash, int(self.config["phash_distance"])):
                stored = other.phash.thumbnail(slot)
                if stored is None:
                    continue
                diff = float(np.abs(stored.astype(np.float32) - thumb.astype(np.float32)).mean())
                if diff <= self.config["thumbnail_tolerance"]:
                    return other.phash.record(slot)
            return None
        found = other.minhash.query(near_item, float(self.config["minhash_threshold"]))
        return None if found is None else found[1]

    def _near_add(
        self, own: _SplitState, leaf: Leaf, near_item: Any, view: BatchView, index: int, key: int
    ) -> None:
        if near_item is None:
            return
        if leaf.role == "image":
            phash, thumb = near_item
            own.phash.add(phash, view.split, view.step, index, view.epoch, key, thumb=thumb)
        else:
            own.minhash.add(near_item, view.split, view.step, index, view.epoch, key)

    def _report(
        self, view: BatchView, state: StateStore, leaf: Leaf, splits: dict[str, _SplitState]
    ) -> list[Finding]:
        train = splits.get("train")
        if train is None:
            return []
        sizes: dict[str, float] = state.get(("epoch_items",), dict)
        epoch_items = sizes.get("train", 0.0)
        coverage = min(1.0, len(train.exact) / epoch_items) if epoch_items else 1.0
        coverage = max(coverage, 1e-3)
        out: list[Finding] = []
        for name in ("val", "test"):
            s = splits.get(name)
            if s is None or s.checked == 0:
                continue
            exact, near = len(s.matched), len(s.near)
            lo, hi = wilson(exact, s.checked)
            rate = min(1.0, exact / s.checked / coverage)
            if exact >= self.config["min_matches"] and rate >= self.config["min_rate"]:
                out.append(
                    self.finding(
                        view,
                        title=f"{name} items also appear in training",
                        severity="error",
                        leaf=leaf,
                        code="exact_overlap",
                        confidence=0.95,
                        evidence={
                            "split": name,
                            "matches": exact,
                            f"{name}_items_checked": s.checked,
                            "estimated_rate": rate,
                            "ci95_low": min(1.0, lo / coverage),
                            "ci95_high": min(1.0, hi / coverage),
                            "train_coverage": coverage,
                        },
                        explanation=(
                            f"About {rate:.0%} of {name} items also appear in training "
                            f"({exact} exact matches among {s.checked} inspected items; 95% "
                            f"interval {min(1.0, lo / coverage):.0%}-{min(1.0, hi / coverage):.0%}"
                            f"). The model is scored on examples it trained on, so {name} metrics "
                            "overstate how well it generalizes."
                        ),
                        fix=FIXES,
                    )
                )
            near_rate = min(1.0, near / s.checked / coverage)
            if near >= self.config["min_matches"] and near_rate >= self.config["near_min_rate"]:
                out.append(
                    self.finding(
                        view,
                        title=f"Near-duplicates of training items in {name}",
                        severity="warning",
                        leaf=leaf,
                        code="near_duplicate",
                        confidence=0.75,
                        evidence={
                            "split": name,
                            "near_matches": near,
                            f"{name}_items_checked": s.checked,
                            "estimated_rate": near_rate,
                            "examples": s.examples[:5],
                            "train_coverage": coverage,
                        },
                        explanation=(
                            f"About {near_rate:.0%} of {name} items are near-duplicates of "
                            "training items (same picture with noise or re-encoding, or text "
                            "that is almost identical). Such items inflate "
                            f"{name} scores much like exact copies."
                        ),
                        fix=FIXES,
                    )
                )
        return out
