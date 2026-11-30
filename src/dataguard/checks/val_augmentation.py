"""The ``val_augmentation`` check: random transforms applied to validation or test data."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.fingerprint import (
    FingerprintStore,
    PhashIndex,
    exact_hash,
    hamming,
    image_phash,
    thumbnail,
)
from dataguard.core.stats import StateStore

FIXES = {
    "torch": (
        "val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),\n"
        "                             transforms.ToTensor(), normalize])  # no Random* here"
    ),
    "tf": "val_ds = val_ds.map(preprocess_eval)  # no tf.image.random_* in the eval pipeline",
    "jax": "# Apply random flips/crops only when train=True; eval must be deterministic.",
}

_POS_CAP = 50_000


class _ValState:
    def __init__(self, state: StateStore) -> None:
        cap = max(1000, state.budget_bytes(0.03) // 200)
        self.exact = FingerprintStore(min(100_000, cap))
        self.phash = PhashIndex(min(50_000, cap), thumbnails=True)
        self.positions: dict[tuple[int, int], tuple[int, int, np.ndarray[Any, Any]]] = {}
        self.stable = 0
        self.changed = 0
        self.flipped = 0


@register_check
class ValAugmentation(Check):
    """Compares validation items across passes to find non-deterministic preprocessing."""

    id = "val_augmentation"
    title = "Random augmentation on validation data"
    description = (
        "Validation must see the same inputs every time, otherwise scores fluctuate between "
        "evaluations for reasons unrelated to the model, early stopping and checkpoint "
        "selection pick noise, and results are not reproducible. The usual cause is reusing "
        "the training transform (RandomCrop, RandomHorizontalFlip, tf.image.random_*) for "
        "the validation set. DataGuard needs at least two validation passes to tell."
    )
    fixes: ClassVar[dict[str, str]] = FIXES
    default_config: ClassVar[dict[str, Any]] = {
        "min_changed": 3,
        "min_changed_fraction": 0.05,
        "flip_tolerance": 0.35,
        "crop_tolerance": 0.8,
        "near_distance": 0,
        "flip_distance": 4,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Image inputs of validation and test watchers qualify."""
        return view.split != "train" and bool(view.images())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Record this pass's items and compare them with earlier passes."""
        leaf = view.images()[0]
        vs: _ValState = state.get(("val_aug", view.split, leaf.name), lambda: _ValState(state))
        indices = view.item_indices if view.item_indices is not None else np.arange(len(leaf.array))
        for i, item in enumerate(leaf.array):
            key = exact_hash(item)
            pos = (view.batch_index, int(indices[i]))
            rec = vs.exact.lookup(key)
            ph = image_phash(item, leaf.layout)
            if rec is not None:
                if rec.epoch < view.epoch:
                    vs.stable += 1
                continue
            vs.exact.add(key, view.split, view.step, int(indices[i]), view.epoch)
            thumb = thumbnail(item, leaf.layout)
            if view.epoch >= 1:
                self._compare(vs, leaf, item, key, ph, thumb, pos, view.epoch)
            vs.phash.add(ph, view.split, view.step, int(indices[i]), view.epoch, key, thumb=thumb)
            if pos not in vs.positions and len(vs.positions) < _POS_CAP:
                vs.positions[pos] = (key, view.epoch, thumb)
        return self._report(view, leaf, vs)

    def _compare(
        self,
        vs: _ValState,
        leaf: Leaf,
        item: np.ndarray[Any, Any],
        key: int,
        ph: int,
        thumb: np.ndarray[Any, Any],
        pos: tuple[int, int],
        epoch: int,
    ) -> None:
        # Hash matches between low-detail images are common, and with a shuffled loader the
        # same position holds a different item; a thumbnail comparison confirms that an
        # earlier item really is this one, flipped or cropped.
        cfg = self.config
        flipped = image_phash(item, leaf.layout, flip=True)
        thumb_flipped = thumb.reshape(8, 8)[:, ::-1].reshape(-1)
        # A mirror-symmetric image hashes the same flipped or not, so it cannot reveal a flip.
        can_flip = hamming(ph, flipped) > cfg["flip_distance"]
        earlier = vs.positions.get(pos)
        if earlier is not None and earlier[1] < epoch and earlier[0] != key:
            if can_flip and _distance(thumb_flipped, earlier[2]) <= cfg["flip_tolerance"]:
                vs.changed += 1
                vs.flipped += 1
                return
            if _distance(thumb, earlier[2]) <= cfg["crop_tolerance"]:
                vs.changed += 1
                return
        if can_flip:
            for _, slot in vs.phash.query_slots(flipped, int(cfg["flip_distance"])):
                rec, stored = vs.phash.record(slot), vs.phash.thumbnail(slot)
                if (
                    rec.epoch < epoch
                    and rec.value != key
                    and stored is not None
                    and _distance(thumb_flipped, stored) <= cfg["flip_tolerance"]
                ):
                    vs.changed += 1
                    vs.flipped += 1
                    return
        for _, slot in vs.phash.query_slots(ph, int(cfg["near_distance"])):
            rec, stored = vs.phash.record(slot), vs.phash.thumbnail(slot)
            if (
                rec.epoch < epoch
                and rec.value != key
                and stored is not None
                and _distance(thumb, stored) <= cfg["crop_tolerance"]
            ):
                vs.changed += 1
                return

    def _report(self, view: BatchView, leaf: Leaf, vs: _ValState) -> list[Finding]:
        total = vs.changed + vs.stable
        if view.epoch < 1 or total == 0:
            return []
        frac = vs.changed / total
        if vs.changed < self.config["min_changed"] or frac < self.config["min_changed_fraction"]:
            return []
        flip_share = vs.flipped / vs.changed
        kind = "random flip" if flip_share >= 0.5 else "random crop or other random transform"
        return [
            self.finding(
                view,
                title="Random augmentation appears to be applied to validation data",
                severity="warning",
                leaf=leaf,
                code="random_val_transform",
                confidence=min(0.95, 0.6 + frac / 2),
                evidence={
                    "split": view.split,
                    "items_changed": vs.changed,
                    "items_stable": vs.stable,
                    "changed_fraction": frac,
                    "flip_share": flip_share,
                    "passes": view.epoch + 1,
                    "likely_transform": kind,
                },
                explanation=(
                    f"{frac:.0%} of {view.split} images that reappeared in a later pass came "
                    f"back altered ({kind}). Random augmentation appears to be applied to "
                    "validation data, so scores change between evaluations for reasons that "
                    "have nothing to do with the model, and model selection picks noise."
                ),
                fix=FIXES,
            )
        ]


def _distance(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
