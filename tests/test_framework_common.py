"""Wrapper behaviour that must hold identically for torch, tf and jax."""

from __future__ import annotations

import logging

import numpy as np
import pytest

import dataguard as dg
from tests.helpers import (
    FRAMEWORKS,
    codes,
    image_batches,
    make_loader,
    raising_check,
    run,
    text_batches,
)


def to_np(x: object) -> np.ndarray:
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def flat_values(batch: object) -> list[np.ndarray]:
    from dataguard.core.batchview import flatten_batch

    return [to_np(v) for _, v in flatten_batch(batch)]


NESTED = [
    {
        "inputs": {"x": np.full((4, 3), i, np.float32), "ids": np.arange(8).reshape(4, 2) + i},
        "y": np.arange(4) + i,
    }
    for i in range(5)
]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("kind", ["tuple", "dict", "nested"])
def test_batches_unchanged_and_in_order(framework: str, kind: str) -> None:
    batches = {"tuple": image_batches(5), "dict": text_batches(5), "nested": NESTED}[kind]
    plain = list(make_loader(framework, batches))
    sess = dg.Session(mode="silent", async_=False, summary_on_exit=False)
    watched = dg.watch(make_loader(framework, batches), session=sess)
    out = list(watched)
    assert len(out) == len(plain) == 5
    for a, b, src in zip(out, plain, batches, strict=True):
        assert type(a) is type(b)
        for va, vb, vs in zip(flat_values(a), flat_values(b), flat_values(src), strict=True):
            np.testing.assert_array_equal(va, vb)
            np.testing.assert_array_equal(va, vs.astype(va.dtype))
    if framework == "jax":
        # Plain Python containers are yielded as the very same objects.
        assert all(a is s for a, s in zip(out, watched._wrapped, strict=True))


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_len_preserved(framework: str) -> None:
    loader = make_loader(framework, image_batches(3))
    watched = dg.watch(loader, session=dg.Session(mode="silent"))
    if framework == "tf":
        with pytest.raises(TypeError):  # from_generator has unknown length, unwrapped too
            len(loader)
        with pytest.raises(TypeError):
            len(watched)
    else:
        assert len(watched) == len(loader) == 3


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_raising_check_does_not_break_iteration(
    framework: str, caplog: pytest.LogCaptureFixture
) -> None:
    with raising_check(), caplog.at_level(logging.WARNING, logger="dataguard"):
        sess = dg.Session(mode="warn", async_=False, summary_on_exit=False)
        loader = dg.watch(make_loader(framework, image_batches(6)), session=sess)
        assert sum(1 for _ in loader) == 6
        assert sum(1 for _ in loader) == 6
    assert caplog.text.count("internal error in check 'test_raising'") == 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_roles_inferred_for_images_and_text(framework: str) -> None:
    sess = dg.Session(mode="silent", async_=False, summary_on_exit=False)
    img = dg.watch(make_loader(framework, image_batches(2, layout="NHWC")), session=sess)
    list(img)
    assert img.watcher.roles.roles == {"0": "image", "1": "label"}
    assert img.watcher.roles.layouts["0"] == "NHWC"
    txt = dg.watch(make_loader(framework, text_batches(2)), session=sess)
    list(txt)
    assert txt.watcher.roles.roles == {
        "input_ids": "tokens",
        "attention_mask": "mask",
        "labels": "label",
    }


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_empty_batch_fires_through_wrapper(framework: str) -> None:
    batches = [(np.zeros((0, 3), np.float32), np.zeros((0,), np.int64))] * 2
    sess = run(framework, batches)
    assert ("empty_batch", "empty_batch") in codes(sess)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_epochs_and_passes_counted(framework: str) -> None:
    sess = dg.Session(mode="silent", async_=False, summary_on_exit=False)
    train = dg.watch(make_loader(framework, image_batches(3)), session=sess)
    val = dg.watch(make_loader(framework, image_batches(2)), role="val", session=sess)
    for _ in range(2):
        list(train)
        list(val)
    list(val)
    assert (train.watcher.passes, train.watcher.step) == (2, 6)
    assert (val.watcher.passes, val.watcher.step) == (3, 6)
    assert sess.watchers["train"] == [train.watcher]
    assert sess.watchers["val"] == [val.watcher]
    assert sess.state.get(("epoch_items",), dict)["val"] == pytest.approx(16)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_raise_mode_raises_on_error(framework: str) -> None:
    from dataguard.checks import base as check_base
    from dataguard.checks.base import Check, register_check

    class AlwaysError(Check):
        id = "test_always_error"

        def run(self, view, state):  # type: ignore[no-untyped-def]
            return [self.finding(view, title="t", severity="error", explanation="x.", fix={})]

    register_check(AlwaysError)
    try:
        sess = dg.Session(mode="raise", summary_on_exit=False)
        loader = dg.watch(make_loader(framework, image_batches(3)), session=sess)
        with pytest.raises(dg.DataGuardError):
            list(loader)
    finally:
        check_base._REGISTRY.pop("test_always_error", None)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_invalid_spec_reported_and_falls_back(framework: str) -> None:
    sess = run(framework, image_batches(2), spec={"image": "pixels"})
    assert ("spec", "invalid_spec") in codes(sess)
    with pytest.raises(dg.core.spec.SpecError):
        run(
            framework,
            image_batches(2),
            spec={"image": "pixels"},
            session=dg.Session(mode="raise", summary_on_exit=False),
        )
