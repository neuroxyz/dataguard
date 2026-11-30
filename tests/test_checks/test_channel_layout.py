"""channel_layout check through every framework wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, clean_image_batches, codes, labeled, natural_images, run


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_clean_nchw_and_nhwc(framework: str) -> None:
    assert codes(run(framework, clean_image_batches(12), layout="NCHW"), "info") == set()
    nhwc = clean_image_batches(12, layout="NHWC")
    assert codes(run(framework, nhwc, layout="NHWC"), "info") == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_spatial_axes_swapped(framework: str) -> None:
    bad = [(np.ascontiguousarray(x.transpose(0, 2, 1, 3)), y) for x, y in clean_image_batches(2)]
    assert bad[0][0].shape == (16, 16, 3, 16)
    sess = run(framework, bad)
    assert codes(sess) == {("channel_layout", "spatial_as_channels")}
    assert sess.findings[0].severity == "error"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_declared_layout_mismatch(framework: str) -> None:
    nhwc = clean_image_batches(2, layout="NHWC")
    sess = run(framework, nhwc, layout="NCHW")
    assert codes(sess) == {("channel_layout", "layout_mismatch")}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_bgr_hint_needs_ten_batches(framework: str) -> None:
    raw = [natural_images(16, seed=i) for i in range(12)]
    bgr = labeled([np.ascontiguousarray(x[:, ::-1]) for x in raw])
    assert codes(run(framework, bgr[:9])) == {("normalization", "scaled_not_normalized")}
    sess = run(framework, bgr)
    assert ("channel_layout", "possible_bgr") in codes(sess, "warning")
    f = next(f for f in sess.findings if f.code == "possible_bgr")
    assert f.confidence <= 0.5 and f.first_step == 9
    assert ("channel_layout", "possible_bgr") not in codes(run(framework, labeled(raw)))


def test_bgr_hint_skips_normalized_images() -> None:
    raw = [natural_images(16, seed=i) for i in range(12)]
    bgr = [np.ascontiguousarray(x[:, ::-1]) for x in raw]
    normalized = labeled([(x - 0.45) / 0.25 for x in bgr])
    assert ("channel_layout", "possible_bgr") not in codes(run("numpy", normalized))
