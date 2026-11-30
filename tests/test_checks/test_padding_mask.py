"""padding_mask check through every framework wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, codes, run, token_batches


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_right_padded_encoder_batches_are_clean(framework: str) -> None:
    assert codes(run(framework, token_batches(), pad_id=0)) == set()
    assert codes(run(framework, token_batches(), role="val", pad_id=0)) == set()
    # pad_id may also be inferred from the data
    assert codes(run(framework, token_batches())) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(
    ("mask", "code"), [("inverted", "mask_inverted"), ("ones", "mask_all_ones")]
)
def test_mask_bugs(framework: str, mask: str, code: str) -> None:
    sess = run(framework, token_batches(mask=mask), pad_id=0)
    assert codes(sess) == {("padding_mask", code)}
    assert sess.findings[0].severity == "error"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_mask_partly_on_padding(framework: str) -> None:
    batches = token_batches()
    for b in batches:
        b["attention_mask"][:4] = 1
    assert codes(run(framework, batches, pad_id=0)) == {("padding_mask", "mask_on_padding")}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_mixed_padding_side(framework: str) -> None:
    sess = run(framework, token_batches(side="mixed"), pad_id=0)
    assert codes(sess) == {("padding_mask", "mixed_padding_side")}
    alternating = [token_batches(1, side=s)[0] for s in ("left", "right") * 3]
    assert codes(run(framework, alternating, pad_id=0)) == {("padding_mask", "mixed_padding_side")}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_right_padding_with_causal_lm_in_eval(framework: str) -> None:
    sess = run(framework, token_batches(), role="val", pad_id=0, causal_lm=True)
    assert codes(sess) == {("padding_mask", "right_padding_causal_lm")}
    assert (
        codes(run(framework, token_batches(side="left"), role="val", pad_id=0, causal_lm=True))
        == set()
    )


def test_pad_equal_to_eos_is_not_flagged() -> None:
    batches = token_batches(pad_id=2)
    for b in batches:
        ids, m = b["input_ids"], b["attention_mask"]
        lengths = m.sum(1)
        rows = np.arange(len(ids))
        ids[rows, lengths] = 2  # EOS == pad, attended
        m[rows, lengths] = 1
    assert codes(run("numpy", batches, pad_id=2)) == set()


def test_additive_float_mask_is_info() -> None:
    batches = token_batches()
    for b in batches:
        b["attention_mask"] = np.where(b["attention_mask"] == 1, 0.0, -1e9).astype(np.float32)
    assert codes(run("numpy", batches, pad_id=0)) == {("padding_mask", "additive_mask")}
