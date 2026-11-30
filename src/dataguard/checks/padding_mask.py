"""The ``padding_mask`` check: attention masks that disagree with the padding they describe."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import fmt_pct, infer_pad_id, pad_positions, token_mask_pairs
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIX_MASK = {
    "torch": "mask = (input_ids != tokenizer.pad_token_id).long()  # 1 = real token, 0 = pad",
    "tf": "mask = tf.cast(input_ids != pad_id, tf.int32)  # 1 = real token, 0 = pad",
    "jax": "mask = (input_ids != pad_id).astype(jnp.int32)  # 1 = real token, 0 = pad",
}
FIX_SIDE = {
    "torch": "tokenizer.padding_side = 'left'  # decoder-only generation; 'right' for encoders",
    "tf": "tokenizer.padding_side = 'left'  # decoder-only generation; 'right' for encoders",
    "jax": "tokenizer.padding_side = 'left'  # decoder-only generation; 'right' for encoders",
}
FIX_ADDITIVE = {
    "torch": "attention_mask = (input_ids != pad_id).long()  # HF models build the -inf bias",
    "tf": "attention_mask = tf.cast(input_ids != pad_id, tf.int32)",
    "jax": "attention_mask = (input_ids != pad_id).astype(jnp.int32)",
}


@register_check
class PaddingMask(Check):
    """Cross-checks token leaves against the mask leaf of the same shape."""

    id = "padding_mask"
    title = "Padding and attention mask"
    description = (
        "The attention mask tells the model which positions are padding. A mask that marks "
        "padding as real, is inverted, or is all ones lets attention and pooling mix pad "
        "embeddings into every representation, which quietly degrades accuracy and makes "
        "results depend on batch composition. Mixed padding sides break position handling, "
        "and right padding breaks batched generation in decoder-only models."
    )
    fixes: ClassVar[dict[str, str]] = FIX_MASK
    default_config: ClassVar[dict[str, Any]] = {
        "pad_attended_fraction": 0.01,
        "inverted_fraction": 0.9,
        "causal_lm": False,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Token leaves with a mask of the same shape qualify."""
        return bool(token_mask_pairs(view))

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Check every token/mask pair."""
        out: list[Finding] = []
        for tok, mask in token_mask_pairs(view):
            ids = np.asarray(tok.array).astype(np.int64)
            m = np.asarray(mask.array)
            if ids.ndim != 2 or ids.size == 0:
                continue
            if mask.is_float and not np.isin(m, (0.0, 1.0)).all():
                out.extend(self._additive(view, state, mask, m))
                continue
            pad_id = self.option(view, "pad_id")
            if pad_id is None:
                pad_id = infer_pad_id(ids)
            if pad_id is None:
                continue
            is_pad, lead, trail = pad_positions(ids, int(pad_id))
            # The first pad of a trailing run (last of a leading run) may be a real EOS when
            # pad == eos, so a 1 there is legitimate.
            boundary = np.zeros_like(is_pad)
            rows = np.arange(len(ids))
            has_trail = (trail > 0) & (trail < ids.shape[1])
            boundary[rows[has_trail], ids.shape[1] - trail[has_trail]] = True
            has_lead = (lead > 0) & (lead < ids.shape[1])
            boundary[rows[has_lead], lead[has_lead] - 1] = True
            attended = m.astype(bool)
            pad = is_pad & ~(boundary & attended)
            out.extend(self._mask(view, state, tok, mask, attended, pad))
            out.extend(self._side(view, state, tok, lead, trail))
        return out

    def _mask(
        self,
        view: BatchView,
        state: StateStore,
        tok: Leaf,
        mask: Leaf,
        attended: np.ndarray[Any, Any],
        pad: np.ndarray[Any, Any],
    ) -> list[Finding]:
        if not pad.any():
            return []
        real = ~pad
        cfg = self.config
        all_ones = bool(attended.all())
        inverted = (
            real.any()
            and float(np.mean(~attended[real])) > cfg["inverted_fraction"]
            and float(np.mean(attended[pad])) > cfg["inverted_fraction"]
        )
        pad_attended = float(np.mean(attended & pad))
        evidence = {
            "tokens": tok.name,
            "mask": mask.name,
            "pad_positions": float(pad.mean()),
            "pad_attended_fraction": pad_attended,
            "real_masked_fraction": float(np.mean(~attended[real])) if real.any() else 0.0,
        }
        if self.confirm(state, view, f"ones:{mask.name}", all_ones):
            return [
                self._error(
                    view,
                    mask,
                    "mask_all_ones",
                    "Mask is all ones despite padding",
                    f"The mask {mask.name!r} is 1 everywhere although "
                    f"{fmt_pct(float(pad.mean()))} of positions are padding. "
                    "Attention and pooling then treat padding as text, so "
                    "outputs depend on how much padding a batch happens to have.",
                    evidence,
                )
            ]
        if self.confirm(state, view, f"inverted:{mask.name}", bool(inverted)):
            return [
                self._error(
                    view,
                    mask,
                    "mask_inverted",
                    "Mask looks inverted",
                    f"The mask {mask.name!r} is 0 on real tokens and 1 on padding. "
                    "The model attends only to padding and ignores the text, so it "
                    "can learn little beyond sequence length.",
                    evidence,
                )
            ]
        hit = pad_attended > cfg["pad_attended_fraction"] and not all_ones
        if self.confirm(state, view, f"padattn:{mask.name}", hit):
            return [
                self._error(
                    view,
                    mask,
                    "mask_on_padding",
                    "Padding is not masked",
                    f"The mask {mask.name!r} is 1 on {fmt_pct(pad_attended)} of "
                    "positions that hold padding. Those pad embeddings leak into "
                    "attention and pooling and blur every representation.",
                    evidence,
                )
            ]
        return []

    def _error(
        self,
        view: BatchView,
        mask: Leaf,
        code: str,
        title: str,
        explanation: str,
        evidence: dict[str, Any],
    ) -> Finding:
        return self.finding(
            view,
            title=title,
            severity="error",
            leaf=mask,
            code=code,
            confidence=0.9,
            evidence=evidence,
            explanation=explanation,
            fix=FIX_MASK,
        )

    def _side(
        self,
        view: BatchView,
        state: StateStore,
        tok: Leaf,
        lead: np.ndarray[Any, Any],
        trail: np.ndarray[Any, Any],
    ) -> list[Finding]:
        left = int(np.sum((lead > 0) & (trail == 0)))
        right = int(np.sum((trail > 0) & (lead == 0)))
        if left + right == 0:
            return []
        sides = state.get(("pad_side", view.split, tok.name), lambda: [0, 0])
        sides[0] += int(left > right)
        sides[1] += int(right > left)
        mixed_batch = left > 0 and right > 0
        mixed_runs = min(sides) >= 1 and max(sides) >= 1
        out: list[Finding] = []
        if self.confirm(state, view, f"mixed:{tok.name}", mixed_batch or mixed_runs):
            out.append(
                self.finding(
                    view,
                    title="Padding side is inconsistent",
                    severity="warning",
                    leaf=tok,
                    code="mixed_padding_side",
                    confidence=0.8,
                    evidence={
                        "tokens": tok.name,
                        "left_padded_rows": left,
                        "right_padded_rows": right,
                        "left_batches": sides[0],
                        "right_batches": sides[1],
                    },
                    explanation=(
                        f"Sequences in {tok.name!r} are left-padded in some places and "
                        "right-padded in others. Position ids and last-token pooling then point "
                        "at different things from batch to batch, which the model cannot learn "
                        "consistently."
                    ),
                    fix=FIX_SIDE,
                )
            )
        causal = bool(self.option(view, "causal_lm", False))
        hit = causal and view.split != "train" and right > left
        if self.confirm(state, view, f"causal:{tok.name}", hit):
            out.append(
                self.finding(
                    view,
                    title="Right padding with a causal LM",
                    severity="warning",
                    leaf=tok,
                    code="right_padding_causal_lm",
                    confidence=0.8,
                    evidence={"tokens": tok.name, "right_padded_rows": right},
                    explanation=(
                        f"{tok.name!r} is right-padded while causal_lm=True during evaluation. "
                        "Decoder-only models continue from the last position, which is then "
                        "padding, so generated text and last-token scores are wrong."
                    ),
                    fix=FIX_SIDE,
                )
            )
        return out

    def _additive(
        self, view: BatchView, state: StateStore, mask: Leaf, m: np.ndarray[Any, Any]
    ) -> list[Finding]:
        if not self.confirm(state, view, f"additive:{mask.name}", True):
            return []
        finite = m[np.isfinite(m)]
        return [
            self.finding(
                view,
                title="Float mask with values other than 0/1",
                severity="info",
                leaf=mask,
                code="additive_mask",
                confidence=0.7,
                evidence={
                    "mask": mask.name,
                    "min": float(finite.min()) if finite.size else 0.0,
                    "max": float(finite.max()) if finite.size else 0.0,
                },
                explanation=(
                    f"The mask {mask.name!r} holds values other than 0 and 1, like an additive "
                    "attention bias (0 / -inf). Models that expect a 0/1 mask build that bias "
                    "themselves, so passing it in can mask the wrong positions."
                ),
                fix=FIX_ADDITIVE,
            )
        ]
