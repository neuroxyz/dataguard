"""tokenizer check through every framework wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, codes, run, token_batches


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_clean_right_and_left_padded(framework: str) -> None:
    for side in ("right", "left"):
        batches = token_batches(side=side, bos_id=1)
        sess = run(framework, batches, vocab_size=1000, pad_id=0, bos_id=1, unk_id=3)
        assert codes(sess) == set(), side


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_wrong_vocab_size(framework: str) -> None:
    sess = run(framework, token_batches(), vocab_size=500, pad_id=0)
    assert codes(sess) == {("tokenizer", "id_out_of_range")}
    f = sess.findings[0]
    assert f.severity == "error" and f.first_step == 0
    assert "resize_token_embeddings" in f.explanation
    assert f.evidence["max_id"] >= 500


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_pad_id_mismatch(framework: str) -> None:
    sess = run(framework, token_batches(pad_id=2), vocab_size=1000, pad_id=0)
    assert ("tokenizer", "pad_id_mismatch") in codes(sess, "warning")
    f = next(f for f in sess.findings if f.code == "pad_id_mismatch")
    assert f.evidence["observed_pad"] == 2 and f.first_step == 2


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_unknown_tokens(framework: str) -> None:
    batches = token_batches()
    for b in batches:
        ids = b["input_ids"]
        ids[(ids != 0) & (np.random.default_rng(0).random(ids.shape) < 0.3)] = 3
    sess = run(framework, batches, vocab_size=1000, pad_id=0, unk_id=3)
    assert codes(sess) == {("tokenizer", "high_unk_rate")}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_missing_bos(framework: str) -> None:
    sess = run(framework, token_batches(), vocab_size=1000, pad_id=0, bos_id=1)
    assert codes(sess) == {("tokenizer", "missing_bos")}


def test_negative_ids_without_vocab() -> None:
    batches = token_batches()
    batches[0]["input_ids"][0, 0] = -1
    assert codes(run("numpy", batches, pad_id=0)) == {("tokenizer", "id_out_of_range")}


def test_unpadded_batches_have_no_pad_findings() -> None:
    rng = np.random.default_rng(0)
    batches = [
        {"input_ids": rng.integers(5, 1000, (8, 16)), "labels": rng.integers(0, 2, 8)}
        for _ in range(5)
    ]
    assert codes(run("numpy", batches, vocab_size=1000, pad_id=0)) == set()
