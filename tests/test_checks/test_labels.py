"""labels check through every framework wrapper, including false-positive guards."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, codes, run

rng = np.random.default_rng(0)


def tab(labels: list[np.ndarray]) -> list[tuple]:
    return [(rng.normal(0, 1, (len(y), 8)).astype(np.float32), y) for y in labels]


def shuffled(n_batches: int = 8, bs: int = 32, k: int = 10, seed: int = 0) -> list[np.ndarray]:
    r = np.random.default_rng(seed)
    return [r.integers(0, k, bs) for _ in range(n_batches)]


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_clean_shuffled_labels(framework: str) -> None:
    assert codes(run(framework, tab(shuffled()), num_classes=10)) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_shuffled_imbalanced_is_clean(framework: str) -> None:
    r = np.random.default_rng(1)
    labels = [(r.random(32) < 0.03).astype(np.int64) for _ in range(30)]
    assert codes(run(framework, tab(labels), num_classes=2), "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_label_out_of_range(framework: str) -> None:
    labels = shuffled()
    labels[3] = labels[3].copy()
    labels[3][0] = 10
    sess = run(framework, tab(labels), num_classes=10)
    assert codes(sess) == {("labels", "label_out_of_range")}
    f = sess.findings[0]
    assert f.severity == "error" and f.first_step == 3 and f.evidence["max"] == 10


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_negative_labels_respect_ignore_index(framework: str) -> None:
    labels = [np.where(y == 0, -100, y) for y in shuffled()]
    assert codes(run(framework, tab(labels), num_classes=10)) == set()
    neg = [y - 1 for y in shuffled()]
    assert codes(run(framework, tab(neg))) == {("labels", "label_out_of_range")}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_float_labels_info(framework: str) -> None:
    labels = [y.astype(np.float32) for y in shuffled()]
    sess = run(framework, tab(labels), num_classes=10)
    assert codes(sess) == {("labels", "float_class_labels")}
    assert sess.findings[0].severity == "info"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_one_hot_rows(framework: str) -> None:
    good = [np.eye(10, dtype=np.float32)[y] for y in shuffled()]
    assert codes(run(framework, tab(good))) == set()
    bad = []
    for y in good:
        y = y.copy()
        y[:4] = 0
        bad.append(y)
    assert codes(run(framework, tab(bad))) == {("labels", "one_hot_rows")}
    assert codes(run(framework, tab(bad), multi_label=True)) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_mixup_soft_labels_are_clean(framework: str) -> None:
    soft = []
    for y in shuffled():
        a = np.eye(10, dtype=np.float32)[y]
        soft.append(0.7 * a + 0.3 * a[::-1])
    assert codes(run(framework, tab(soft))) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_sorted_training_data(framework: str) -> None:
    ordered = np.sort(np.repeat(np.arange(10), 64))
    labels = [ordered[i : i + 32] for i in range(0, 320, 32)]
    sess = run(framework, tab(labels), num_classes=10)
    assert ("labels", "unshuffled") in codes(sess, "warning")
    # The same order on a validation loader is legitimate.
    assert ("labels", "unshuffled") not in codes(run(framework, tab(labels), role="val"))


def test_single_class_batches_from_sorted_data() -> None:
    ordered = np.repeat(np.arange(5), 320)
    labels = [ordered[i : i + 32] for i in range(0, 1600, 32)]
    sess = run("numpy", tab(labels), num_classes=5)
    assert ("labels", "unshuffled") in codes(sess, "warning")
    assert ("labels", "batch_imbalance") in codes(sess)


def test_descending_order_detected() -> None:
    ordered = np.sort(np.repeat(np.arange(10), 64))[::-1]
    labels = [ordered[i : i + 32] for i in range(0, 320, 32)]
    assert ("labels", "unshuffled") in codes(run("numpy", tab(labels)), "warning")
