"""The ``tokenizer`` check: token ids that do not fit the model's vocabulary or special ids."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from dataguard.checks._util import edge_runs, fmt_pct, infer_pad_id
from dataguard.checks.base import Check, register_check
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.stats import StateStore

FIX_VOCAB = {
    "torch": (
        "model.resize_token_embeddings(len(tokenizer))  # Hugging Face, after adding tokens\n"
        "# or load the tokenizer that matches the checkpoint"
    ),
    "tf": "model.resize_token_embeddings(len(tokenizer))  # or Embedding(input_dim=vocab_size)",
    "jax": "# Flax: make nn.Embed(num_embeddings=len(tokenizer)) and reload matching weights",
}
FIX_UNK = {
    "torch": "tokenizer = AutoTokenizer.from_pretrained(same_checkpoint_as_model)",
    "tf": "tokenizer = AutoTokenizer.from_pretrained(same_checkpoint_as_model)",
    "jax": "tokenizer = AutoTokenizer.from_pretrained(same_checkpoint_as_model)",
}
FIX_PAD = {
    "torch": "model.config.pad_token_id = tokenizer.pad_token_id  # and pass the same to dg.watch",
    "tf": "model.config.pad_token_id = tokenizer.pad_token_id  # and pass the same to dg.watch",
    "jax": "pad_id = tokenizer.pad_token_id  # use it in the model, the loss mask and dg.watch",
}
FIX_BOS = {
    "torch": "tokenizer(text, add_special_tokens=True)  # or prepend tokenizer.bos_token_id",
    "tf": "tokenizer(text, add_special_tokens=True)  # or prepend tokenizer.bos_token_id",
    "jax": "tokenizer(text, add_special_tokens=True)  # or prepend tokenizer.bos_token_id",
}


@register_check
class Tokenizer(Check):
    """Compares token ids with ``vocab_size``, ``pad_id``, ``bos_id`` and ``unk_id``."""

    id = "tokenizer"
    title = "Tokenizer and model agreement"
    description = (
        "A tokenizer that does not match the model produces ids the embedding table was "
        "not trained for. Ids beyond the vocabulary crash on CPU but can silently read "
        "garbage memory on some accelerators; a wrong tokenizer floods the input with unknown "
        "tokens; a pad id the model does not know means padding is treated as text; and a "
        "missing BOS token shifts every position the model was pretrained on."
    )
    fixes: ClassVar[dict[str, str]] = FIX_VOCAB
    default_config: ClassVar[dict[str, Any]] = {
        "unk_rate": 0.05,
        "pad_row_fraction": 0.3,
        "bos_missing_fraction": 0.5,
    }

    def applies_to(self, view: BatchView) -> bool:
        """Integer token leaves qualify."""
        return any(leaf.is_integer and leaf.array.ndim == 2 for leaf in view.tokens())

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        """Check every 2-D integer token leaf."""
        out: list[Finding] = []
        for leaf in view.tokens():
            if not leaf.is_integer or leaf.array.ndim != 2 or leaf.array.size == 0:
                continue
            ids = np.asarray(leaf.array).astype(np.int64)
            out.extend(self._range(view, leaf, ids))
            pad_id = self.option(view, "pad_id")
            non_pad = ids[ids != pad_id] if pad_id is not None else ids.reshape(-1)
            out.extend(self._unk(view, state, leaf, non_pad))
            out.extend(self._pad(view, state, leaf, ids, pad_id))
            out.extend(self._bos(view, state, leaf, ids, pad_id))
        return out

    def _range(self, view: BatchView, leaf: Leaf, ids: np.ndarray[Any, Any]) -> list[Finding]:
        vocab = self.option(view, "vocab_size")
        bad = ids < 0
        if vocab is not None:
            bad |= ids >= int(vocab)
        if not bad.any():
            return []
        return [
            self.finding(
                view,
                title="Token ids outside the vocabulary",
                severity="error",
                leaf=leaf,
                code="id_out_of_range",
                confidence=1.0,
                evidence={
                    "leaf": leaf.name,
                    "min_id": int(ids.min()),
                    "max_id": int(ids.max()),
                    "vocab_size": int(vocab) if vocab is not None else -1,
                    "fraction_bad": float(bad.mean()),
                },
                explanation=(
                    f"Token ids in {leaf.name!r} range {int(ids.min())}..{int(ids.max())} but "
                    f"the vocabulary has {vocab if vocab is not None else 'no negative'} ids. "
                    "This is the classic tokenizer/model mismatch: the embedding lookup goes "
                    "out of bounds, which can read garbage instead of failing on accelerators. "
                    "For Hugging Face models call resize_token_embeddings after adding tokens."
                ),
                fix=FIX_VOCAB,
            )
        ]

    def _unk(
        self, view: BatchView, state: StateStore, leaf: Leaf, non_pad: np.ndarray[Any, Any]
    ) -> list[Finding]:
        unk_id = self.option(view, "unk_id")
        if unk_id is None or non_pad.size == 0:
            return []
        rate = float(np.mean(non_pad == int(unk_id)))
        if not self.confirm(state, view, f"unk:{leaf.name}", rate > self.config["unk_rate"]):
            return []
        return [
            self.finding(
                view,
                title="Many unknown tokens",
                severity="warning",
                leaf=leaf,
                code="high_unk_rate",
                confidence=0.85,
                evidence={"leaf": leaf.name, "unk_rate": rate, "unk_id": int(unk_id)},
                explanation=(
                    f"{fmt_pct(rate)} of non-pad tokens in {leaf.name!r} are the unknown token. "
                    "The tokenizer probably does not match the text or the model, so a large "
                    "part of every input reaches the model as the same meaningless id."
                ),
                fix=FIX_UNK,
            )
        ]

    def _pad(
        self,
        view: BatchView,
        state: StateStore,
        leaf: Leaf,
        ids: np.ndarray[Any, Any],
        pad_id: Any,
    ) -> list[Finding]:
        if pad_id is None or ids.shape[1] < 3:
            return []
        observed = infer_pad_id(ids)
        if observed is None:
            return []
        lead, trail = edge_runs(ids, observed)
        frac = float(np.mean((lead >= 2) | (trail >= 2)))
        hit = observed != int(pad_id) and frac >= self.config["pad_row_fraction"]
        if not self.confirm(state, view, f"pad:{leaf.name}", hit):
            return []
        return [
            self.finding(
                view,
                title="Padding token differs from model pad_id",
                severity="warning",
                leaf=leaf,
                code="pad_id_mismatch",
                confidence=0.8,
                evidence={
                    "leaf": leaf.name,
                    "observed_pad": observed,
                    "pad_id": int(pad_id),
                    "rows_padded": frac,
                },
                explanation=(
                    f"Sequences in {leaf.name!r} are padded with id {observed}, but the model's "
                    f"pad_id is {int(pad_id)}. The padding token differs from model pad_id, so "
                    "padding is embedded and attended to as if it were real text, and losses "
                    "that ignore pad positions count it."
                ),
                fix=FIX_PAD,
            )
        ]

    def _bos(
        self,
        view: BatchView,
        state: StateStore,
        leaf: Leaf,
        ids: np.ndarray[Any, Any],
        pad_id: Any,
    ) -> list[Finding]:
        bos_id = self.option(view, "bos_id")
        if bos_id is None:
            return []
        if pad_id is not None:
            lead, _ = edge_runs(ids, int(pad_id))
            first = ids[np.arange(len(ids)), np.minimum(lead, ids.shape[1] - 1)]
        else:
            first = ids[:, 0]
        missing = float(np.mean(first != int(bos_id)))
        hit = missing > self.config["bos_missing_fraction"]
        if not self.confirm(state, view, f"bos:{leaf.name}", hit):
            return []
        return [
            self.finding(
                view,
                title="BOS token missing",
                severity="warning",
                leaf=leaf,
                code="missing_bos",
                confidence=0.8,
                evidence={"leaf": leaf.name, "bos_id": int(bos_id), "rows_missing": missing},
                explanation=(
                    f"{fmt_pct(missing)} of rows in {leaf.name!r} do not start with the BOS "
                    f"token ({int(bos_id)}). Models pretrained with BOS rely on it as an anchor "
                    "position; without it fine-tuning starts from a shifted input distribution."
                ),
                fix=FIX_BOS,
            )
        ]
