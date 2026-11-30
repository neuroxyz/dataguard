"""The ``channel_layout`` check: channel axis in the wrong place, and a BGR channel-order hint."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import item_channel_means
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIX_LAYOUT = {
    "torch": "x = x.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW, which nn.Conv2d expects",
    "tf": "x = tf.transpose(x, [0, 2, 3, 1])  # NCHW -> NHWC, which Keras Conv2D expects",
    "jax": "x = jnp.transpose(x, (0, 2, 3, 1))  # NCHW -> NHWC, which flax.linen.Conv expects",
}
FIX_SWAP = {
    "torch": "x = x.permute(0, 2, 1, 3)  # check every permute/transpose: B, C, H, W",
    "tf": "x = tf.transpose(x, [0, 1, 3, 2])  # check every transpose: B, H, W, C",
    "jax": "x = jnp.swapaxes(x, 2, 3)  # check every transpose: B, H, W, C",
}
FIX_BGR = {
    "torch": "img = img[..., ::-1]  # OpenCV loads BGR: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)",
    "tf": "x = tf.reverse(x, axis=[-1])  # convert BGR (e.g. from OpenCV) to RGB",
    "jax": "x = x[..., ::-1]  # convert BGR (e.g. from OpenCV) to RGB",
}


@register_check
class ChannelLayout(Check):
    """Checks where the channel axis of image batches is, and hints at BGR channel order."""

    id = "channel_layout"
    title = "Image channel layout"
    description = (
        "A convolution happily runs on an image whose axes are in the wrong order when the "
        "shapes happen to fit, e.g. a (B, 224, 3, 224) tensor from a wrong permute, or an "
        "NHWC batch reshaped instead of transposed. The model then convolves over a mix of "
        "rows and colors and learns far less. Separately, images loaded with OpenCV are BGR; "
        "a model pretrained on RGB sees swapped colors and loses accuracy."
    )
    fixes: ClassVar[dict[str, str]] = FIX_LAYOUT
    default_config: ClassVar[dict[str, Any]] = {
        "bgr_min_batches": 10,
        "bgr_ratio": 0.9,
        "bgr_confidence": 0.4,
    }

    def applies_to(self, view: BatchView) -> bool:
        """4-D image leaves qualify."""
        return any(leaf.array.ndim == 4 for leaf in view.images())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Check the layout of every 4-D image leaf, then the BGR hint."""
        out: list[Finding] = []
        declared = self.option(view, "layout")
        for leaf in view.images():
            if leaf.array.ndim != 4:
                continue
            shape = tuple(int(s) for s in leaf.array.shape)
            if self._looks_swapped(shape):
                out.append(self._swapped(view, leaf, shape))
                continue
            if declared and leaf.layout and leaf.layout != declared:
                out.append(self._mismatch(view, leaf, shape, str(declared)))
                continue
            out.extend(self._bgr(view, state, leaf))
        return out

    @staticmethod
    def _looks_swapped(shape: tuple[int, ...]) -> bool:
        _, a, b, c = shape
        channel_like = (1, 3, 4)
        return b in (1, 3) and a >= 8 and c >= 8 and a not in channel_like and c not in channel_like

    def _swapped(self, view: BatchView, leaf: Leaf, shape: tuple[int, ...]) -> Finding:
        return self.finding(
            view,
            title="Spatial and channel axes are mixed up",
            severity="error",
            leaf=leaf,
            code="spatial_as_channels",
            confidence=0.9,
            evidence={"leaf": leaf.name, "shape": list(shape), "channel_axis_found": 2},
            explanation=(
                f"Image {leaf.name!r} has shape {shape}: the channel-sized axis sits between "
                "the two spatial axes, which no framework uses. A wrong permute or reshape put "
                "it there, so convolutions mix image rows with colors and the model learns "
                "far less while training runs normally."
            ),
            fix=FIX_SWAP,
        )

    def _mismatch(
        self, view: BatchView, leaf: Leaf, shape: tuple[int, ...], declared: str
    ) -> Finding:
        return self.finding(
            view,
            title=f"Images are {leaf.layout}, but {declared} was declared",
            severity="error",
            leaf=leaf,
            code="layout_mismatch",
            confidence=0.9,
            evidence={
                "leaf": leaf.name,
                "shape": list(shape),
                "declared": declared,
                "observed": leaf.layout,
            },
            explanation=(
                f"Image {leaf.name!r} has shape {shape}, which is {leaf.layout}, but the "
                f"model expects {declared}. If the first layer's channel count happens to "
                "match a spatial size the model runs anyway, convolving over the wrong axes."
            ),
            fix=FIX_LAYOUT,
        )

    def _bgr(self, view: BatchView, state: StateStore, leaf: Leaf) -> list[Finding]:
        if leaf.channel_axis is None or leaf.array.shape[leaf.channel_axis] != 3:
            return []
        # After per-channel normalization the channel means carry no color information, only
        # normalization constants, so the hint is limited to raw pixel ranges; split_drift
        # covers normalized inputs by comparing train with validation.
        if float(np.nanmin(leaf.array)) < 0:
            return []
        means = item_channel_means(leaf)
        means = means[np.isfinite(means).all(axis=1)]
        if len(means) == 0:
            return []
        m = means.mean(axis=0)
        counts = state.get(("bgr", view.split, leaf.name), lambda: [0, 0])
        counts[1] += 1
        if m[0] < m[2]:
            counts[0] += 1
        hits, seen = counts
        cfg = self.config
        if seen < cfg["bgr_min_batches"] or hits < cfg["bgr_ratio"] * seen or not m[0] < m[2]:
            return []
        return [
            self.finding(
                view,
                title="Images may be BGR instead of RGB",
                severity="warning",
                leaf=leaf,
                code="possible_bgr",
                confidence=float(cfg["bgr_confidence"]),
                evidence={
                    "leaf": leaf.name,
                    "batches_blue_first": hits,
                    "batches": seen,
                    "channel_means": m.round(4),
                },
                explanation=(
                    f"In {hits} of {seen} batches channel 0 of {leaf.name!r} is darker on "
                    "average than channel 2. In natural RGB photos blue is usually the darkest "
                    "channel, so the images may be BGR (OpenCV's default); a model pretrained "
                    "on RGB then sees swapped colors. This is only a hint: some datasets are "
                    "genuinely blue-heavy."
                ),
                fix=FIX_BGR,
            )
        ]
