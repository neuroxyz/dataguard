"""Bug catalog: each bug turns a clean pipeline config into a buggy one.

Bugs are pure functions of the config, so the same bug is injected identically into the
PyTorch, TensorFlow and JAX pipelines built from it. Each entry also names the check that
is expected to report it and the dataset kinds it applies to.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PipelineConfig:
    """Everything that defines a train/val pipeline, clean by default."""

    kind: str
    # data-level corruption
    labels_shuffled_per_epoch: bool = False
    labels_permuted_once: bool = False
    overlap_exact: float = 0.0
    overlap_near: float = 0.0
    label_out_of_range: float = 0.0
    nan_fraction: float = 0.0
    sort_train_by_label: bool = False
    # preprocessing
    scale_pixels: bool = True
    normalize_train: bool = True
    normalize_val: bool = True
    normalize_twice: bool = False
    val_bgr: bool = False
    swap_layout: bool = False
    val_flip: bool = False
    val_crop: bool = False
    train_shuffle: bool = True
    # text
    declared_vocab_size: int | None = None
    pad_value: int | None = None
    mask: str = "ok"
    padding_side: str = "right"
    # legitimate quirks
    train_augment: bool = False
    imbalance: float = 0.0
    mixup: bool = False
    extra_watch: dict[str, object] = field(default_factory=dict)


Bug = Callable[[PipelineConfig], PipelineConfig]


@dataclass(frozen=True)
class BugSpec:
    """A catalog entry."""

    name: str
    apply: Bug
    expected_check: str | None
    kinds: tuple[str, ...]
    description: str


def _r(**changes: object) -> Bug:
    return lambda cfg: dataclasses.replace(cfg, **changes)


ALL = ("vision", "text", "tabular")

BUGS: dict[str, BugSpec] = {
    b.name: b
    for b in [
        BugSpec(
            "labels_shuffled_per_epoch",
            _r(labels_shuffled_per_epoch=True),
            "label_consistency",
            ALL,
            "train labels re-permuted every epoch",
        ),
        BugSpec(
            "labels_permuted_once",
            _r(labels_permuted_once=True),
            "label_learnability",
            ALL,
            "train labels permuted once, consistently wrong",
        ),
        BugSpec(
            "train_val_overlap_exact",
            _r(overlap_exact=0.1),
            "split_overlap",
            ALL,
            "10% of val items copied from train",
        ),
        BugSpec(
            "train_val_overlap_near",
            _r(overlap_near=0.1),
            "split_overlap",
            ALL,
            "10% of val items copied from train with light noise",
        ),
        BugSpec(
            "val_random_flip",
            _r(val_flip=True),
            "val_augmentation",
            ("vision",),
            "random horizontal flip in the val pipeline",
        ),
        BugSpec(
            "val_random_crop",
            _r(val_crop=True),
            "val_augmentation",
            ("vision",),
            "random pad-and-crop in the val pipeline",
        ),
        BugSpec(
            "pixels_unscaled",
            _r(scale_pixels=False, normalize_train=False, normalize_val=False),
            "normalization",
            ("vision",),
            "float pixels left in [0, 255]",
        ),
        BugSpec(
            "val_unnormalized",
            _r(normalize_val=False),
            "split_drift",
            ("vision", "tabular"),
            "val skips the normalization step",
        ),
        BugSpec(
            "double_normalization",
            _r(normalize_twice=True),
            "normalization",
            ("vision",),
            "Normalize applied twice",
        ),
        BugSpec(
            "val_bgr", _r(val_bgr=True), "split_drift", ("vision",), "val images loaded as BGR"
        ),
        BugSpec(
            "nchw_nhwc_swap",
            _r(swap_layout=True),
            "channel_layout",
            ("vision",),
            "wrong permute puts channels between the spatial axes",
        ),
        BugSpec(
            "train_not_shuffled",
            _r(sort_train_by_label=True, train_shuffle=False),
            "labels",
            ALL,
            "train set sorted by label and not shuffled",
        ),
        BugSpec(
            "label_out_of_range",
            _r(label_out_of_range=0.02),
            "labels",
            ALL,
            "2% of train labels equal num_classes",
        ),
        BugSpec(
            "wrong_vocab_size",
            _r(declared_vocab_size=20_000),
            "tokenizer",
            ("text",),
            "model vocabulary smaller than the tokenizer's",
        ),
        BugSpec(
            "pad_id_mismatch",
            _r(pad_value=102),
            "tokenizer",
            ("text",),
            "sequences padded with [SEP] while the model's pad_id is 0",
        ),
        BugSpec(
            "mask_inverted",
            _r(mask="inverted"),
            "padding_mask",
            ("text",),
            "attention mask 0 on tokens and 1 on padding",
        ),
        BugSpec(
            "mask_all_ones",
            _r(mask="ones"),
            "padding_mask",
            ("text",),
            "attention mask all ones despite padding",
        ),
        BugSpec(
            "mixed_padding_side",
            _r(padding_side="mixed"),
            "padding_mask",
            ("text",),
            "half the rows left-padded, half right-padded",
        ),
        BugSpec(
            "nan_injection",
            _r(nan_fraction=0.005),
            "nonfinite",
            ("vision", "tabular"),
            "0.5% of train items contain a NaN",
        ),
    ]
}

CLEAN_VARIANTS: dict[str, BugSpec] = {
    b.name: b
    for b in [
        BugSpec("clean", _r(), None, ALL, "clean baseline"),
        BugSpec(
            "quirk_train_augmentation",
            _r(train_augment=True),
            None,
            ALL,
            "random augmentation on train only (flip/crop, token dropout, feature noise)",
        ),
        BugSpec(
            "quirk_class_imbalance",
            _r(imbalance=0.5),
            None,
            ALL,
            "class 0 makes up half of both splits",
        ),
        BugSpec(
            "quirk_mixup_soft_labels",
            _r(mixup=True, extra_watch={"soft_labels": True}),
            None,
            ("vision", "tabular"),
            "mixup with soft labels and soft_labels=True",
        ),
    ]
}


def applicable(kind: str) -> list[BugSpec]:
    """Bugs and clean variants that apply to a dataset kind, bugs first."""
    return [b for b in BUGS.values() if kind in b.kinds] + [
        b for b in CLEAN_VARIANTS.values() if kind in b.kinds
    ]
