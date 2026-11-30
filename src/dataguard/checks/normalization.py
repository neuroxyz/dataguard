"""The ``normalization`` check: unscaled, unnormalized, doubly normalized or constant inputs."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import finite, pixel_values
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIX_UNSCALED = {
    "torch": (
        "transforms.Compose([transforms.ToTensor(),  # uint8 [0,255] -> float [0,1]\n"
        "                    transforms.Normalize(mean, std)])"
    ),
    "tf": "ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))",
    "jax": "x = jnp.asarray(x, jnp.float32) / 255.0",
}
FIX_NORMALIZE = {
    "torch": "transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
    "tf": "x = (x - mean) / std  # or keras.layers.Normalization(mean=mean, variance=std**2)",
    "jax": "x = (x - jnp.asarray(mean)) / jnp.asarray(std)",
}
FIX_DOUBLE = {
    "torch": (
        "# Apply ToTensor/Normalize exactly once: check the dataset's transform AND any\n"
        "# normalization inside the model or the training step."
    ),
    "tf": (
        "# Rescale/Normalize exactly once: check ds.map(...) AND keras.layers.Rescaling or\n"
        "# Normalization layers inside the model."
    ),
    "jax": "# Normalize exactly once: check the input pipeline AND the model's __call__.",
}
FIX_CONSTANT = {
    "torch": "assert x.std() > 0, 'constant input: check the transform and the file loading'",
    "tf": "tf.debugging.assert_greater(tf.math.reduce_std(x), 0.0)",
    "jax": "assert float(jnp.std(x)) > 0, 'constant input'",
}


@register_check
class Normalization(Check):
    """Checks the value range and statistics of image and tabular inputs."""

    id = "normalization"
    title = "Input scaling and normalization"
    description = (
        "Networks are initialized and tuned for inputs of roughly zero mean and unit "
        "variance. Raw [0, 255] pixels saturate activations and make the effective learning "
        "rate hundreds of times too large; inputs normalized twice are squeezed or stretched "
        "far from that range; a constant input carries no information at all. None of these "
        "crash: the model just trains worse or not at all."
    )
    fixes: ClassVar[dict[str, str]] = FIX_UNSCALED
    default_config: ClassVar[dict[str, Any]] = {
        "unscaled_max": 2.0,
        "scaled_mean_range": (0.3, 0.6),
        "scaled_std_range": (0.2, 0.35),
        "double_norm_std": 0.35,
        "double_norm_mean": 0.25,
        "expect_normalized": False,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Float image and tabular leaves qualify."""
        return any(leaf.is_float for leaf in view.images() + view.tabular())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Check every float image and tabular leaf."""
        out: list[Finding] = []
        for leaf in view.images() + view.tabular():
            if not leaf.is_float or leaf.array.size == 0:
                continue
            out.extend(self._constant(view, state, leaf))
            if leaf.role == "image":
                out.extend(self._image(view, state, leaf))
        return out

    def _constant(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        values = finite(leaf.array)
        hit = len(leaf.array) > 1 and values.size > 1 and float(values.std()) == 0.0
        if not self.confirm(state, view, f"constant:{leaf.name}", hit):
            return []
        return [
            self.finding(
                view,
                title="Input is constant",
                severity="warning",
                leaf=leaf,
                code="constant_input",
                confidence=0.9,
                evidence={"leaf": leaf.name, "value": float(values[0]), "std": 0.0},
                explanation=(
                    f"Every value of {leaf.name!r} in the inspected batches is the same "
                    f"({float(values[0]):.4g}). A constant input carries no information, so "
                    "the model can only learn the label prior; this usually means a transform "
                    "or loader returns a placeholder (zeros, a blank image, a filled NaN)."
                ),
                fix=FIX_CONSTANT,
            )
        ]

    def _image(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        cfg = self.config
        px = pixel_values(leaf)
        px = px[np.isfinite(px).all(axis=1)]
        if px.size == 0:
            return []
        stats = state.stats("normalization", view.split, leaf.name)
        stats.update(px)
        lo, hi = float(px.min()), float(px.max())
        # Decide on this batch's statistics so one outlier batch cannot taint later ones;
        # confirm() supplies the consistency across batches.
        mean, std = px.mean(axis=0), px.std(axis=0)
        out: list[Finding] = []
        evidence = {
            "leaf": leaf.name,
            "min": lo,
            "max": hi,
            "channel_mean": stats.mean.round(4),
            "channel_std": stats.std.round(4),
            "batches": stats.batches,
        }

        unscaled = lo >= 0 and cfg["unscaled_max"] < hi <= 255.5
        if self.confirm(state, view, f"unscaled:{leaf.name}", unscaled):
            out.append(
                self.finding(
                    view,
                    title="Pixels are not scaled",
                    severity="error",
                    leaf=leaf,
                    code="pixels_not_scaled",
                    confidence=0.95,
                    evidence=evidence,
                    explanation=(
                        f"Float image {leaf.name!r} has values up to {hi:.1f}, i.e. raw "
                        "[0, 255] pixels. Inputs about 100x larger than expected saturate "
                        "activations and blow up early gradients, so the model trains much "
                        "worse than it should without any error being raised."
                    ),
                    fix=FIX_UNSCALED,
                )
            )
            return out

        tiny = lo >= 0 and 0 < hi <= 1.5 / 255
        negative_small = (
            lo < 0
            and bool((np.abs(mean) < cfg["double_norm_mean"]).all())
            and bool((std < cfg["double_norm_std"]).all())
        )
        stretched = lo < -1 and bool((np.abs(mean) > 1.0).all()) and bool((std > 2.0).all())
        double = tiny or negative_small or stretched
        if self.confirm(state, view, f"double:{leaf.name}", double):
            how = (
                "values never exceed 1/255, as if pixels were divided by 255 twice"
                if tiny
                else "the per-channel statistics are far from what one normalization gives"
            )
            out.append(
                self.finding(
                    view,
                    title="Input may be normalized twice",
                    severity="warning",
                    leaf=leaf,
                    code="double_normalization",
                    confidence=0.7,
                    evidence=evidence,
                    explanation=(
                        f"Image {leaf.name!r} looks normalized twice: {how}. The model then "
                        "sees inputs squeezed or stretched far from unit scale, which slows or "
                        "derails training while every step still runs normally."
                    ),
                    fix=FIX_DOUBLE,
                )
            )
            return out

        m_lo, m_hi = cfg["scaled_mean_range"]
        s_lo, s_hi = cfg["scaled_std_range"]
        scaled_only = (
            lo >= 0
            and hi <= 1.0
            and bool(((mean >= m_lo) & (mean <= m_hi)).all())
            and bool(((std >= s_lo) & (std <= s_hi)).all())
        )
        if self.confirm(state, view, f"scaled:{leaf.name}", scaled_only):
            expect = bool(self.option(view, "expect_normalized", False))
            out.append(
                self.finding(
                    view,
                    title="Pixels are scaled to [0, 1] but not normalized",
                    severity="warning" if expect else "info",
                    leaf=leaf,
                    code="scaled_not_normalized",
                    confidence=0.6,
                    evidence=evidence,
                    explanation=(
                        f"Image {leaf.name!r} is in [0, 1] with channel means around "
                        f"{float(stats.mean.mean()):.2f}, so it was scaled but not mean/std "
                        "normalized. That is fine for models with their own normalization, but "
                        "pretrained backbones expect normalized inputs and fine-tune worse "
                        "without it."
                    ),
                    fix=FIX_NORMALIZE,
                )
            )
        return out
