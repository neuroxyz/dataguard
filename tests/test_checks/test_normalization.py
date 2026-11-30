"""normalization check: injected bugs and realistic clean pipelines."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import (
    FRAMEWORKS,
    clean_image_batches,
    codes,
    labeled,
    natural_images,
    normalize,
    run,
)


def raw(n: int = 6) -> list[np.ndarray]:
    return [natural_images(16, seed=i) for i in range(n)]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_imagenet_style_normalized_batches_are_clean(framework: str, layout: str) -> None:
    assert codes(run(framework, clean_image_batches(layout=layout)), "info") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_grayscale_images_are_clean(framework: str) -> None:
    rng = np.random.default_rng(0)
    mnist_like = [
        ((rng.random((16, 1, 28, 28)) > 0.8).astype(np.float32) - 0.13) / 0.31 for _ in range(6)
    ]
    assert codes(run(framework, labeled(mnist_like)), "warning") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_pixels_not_scaled(framework: str) -> None:
    sess = run(framework, labeled([x * 255 for x in raw()]))
    assert codes(sess, "warning") == {("normalization", "pixels_not_scaled")}
    f = sess.findings[0]
    assert f.severity == "error" and f.evidence["max"] > 200 and f.first_step == 2


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_scaled_but_not_normalized_is_info(framework: str) -> None:
    sess = run(framework, labeled(raw()))
    assert codes(sess) == {("normalization", "scaled_not_normalized")}
    assert sess.findings[0].severity == "info"
    strict = run(framework, labeled(raw()), expect_normalized=True)
    assert strict.findings[0].severity == "warning"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_double_normalization(framework: str) -> None:
    twice = [normalize(normalize(x)) for x in raw()]
    assert codes(run(framework, labeled(twice)), "warning") == {
        ("normalization", "double_normalization")
    }
    divided_twice = [x / 255 for x in raw()]
    assert codes(run(framework, labeled(divided_twice)), "warning") == {
        ("normalization", "double_normalization")
    }


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_constant_input(framework: str) -> None:
    sess = run(framework, labeled([np.zeros((16, 3, 8, 8), np.float32)] * 4))
    assert ("normalization", "constant_input") in codes(sess, "warning")


def test_single_bad_batch_is_not_enough() -> None:
    batches = clean_image_batches(6)
    batches[2] = (batches[2][0] * 0 + 200, batches[2][1])
    assert codes(run("numpy", batches), "warning") == set()


def test_tabular_constant_and_regular() -> None:
    rng = np.random.default_rng(0)
    ok = [(rng.normal(0, 5, (16, 20)).astype(np.float32), rng.integers(0, 5, 16)) for _ in range(4)]
    assert codes(run("numpy", ok)) == set()
    const = [(np.ones((16, 20), np.float32), rng.integers(0, 5, 16)) for _ in range(4)]
    assert codes(run("numpy", const)) == {("normalization", "constant_input")}
