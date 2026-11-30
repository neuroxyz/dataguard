"""nonfinite check through every framework wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import FRAMEWORKS, clean_image_batches, codes, run


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_clean_batches_have_no_findings(framework: str) -> None:
    assert codes(run(framework, clean_image_batches())) == set()


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_nan_reported_immediately(framework: str) -> None:
    batches = clean_image_batches(3)
    x = batches[1][0].copy()
    x[2, 0, 3, 3] = np.nan
    x[5, 1, 0, 0] = np.inf
    batches[1] = (x, batches[1][1])
    sess = run(framework, batches)
    assert codes(sess) == {("nonfinite", "nonfinite")}
    (f,) = sess.findings
    assert f.severity == "error" and f.first_step == 1 and f.leaf == "0"
    assert f.evidence["nan_count"] == 1 and f.evidence["inf_count"] == 1
    assert f.evidence["items_affected"] == 2
    assert set(f.fix) == {"torch", "tf", "jax"}


def test_tabular_nan_and_integer_leaves_ignored() -> None:
    x = np.zeros((8, 5), np.float32)
    x[0, 0] = np.nan
    sess = run("numpy", [(x, np.arange(8))])
    assert ("nonfinite", "nonfinite") in codes(sess)
