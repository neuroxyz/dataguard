"""Role inference on realistic batch shapes and spec validation."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from dataguard.core.spec import SpecError, image_layout, infer_roles, parse_spec

rng = np.random.default_rng(0)
f32 = np.float32


def roles(leaves: list, spec: dict | None = None) -> dict[str, str]:
    return infer_roles(leaves, spec=spec, log=False).roles


@pytest.mark.parametrize(
    ("leaves", "expected"),
    [
        # 1. torchvision CIFAR batch
        (
            [("0", rng.random((8, 3, 32, 32), f32)), ("1", np.arange(8))],
            {"0": "image", "1": "label"},
        ),
        # 2. Keras/tf.data NHWC batch
        (
            [("0", rng.random((8, 224, 224, 3), f32)), ("1", np.arange(8))],
            {"0": "image", "1": "label"},
        ),
        # 3. MNIST grayscale NCHW
        (
            [("0", rng.random((8, 1, 28, 28), f32)), ("1", np.arange(8))],
            {"0": "image", "1": "label"},
        ),
        # 4. HF text classification dict
        (
            [
                ("input_ids", rng.integers(0, 30000, (8, 128))),
                ("attention_mask", np.ones((8, 128), np.int64)),
                ("token_type_ids", np.zeros((8, 128), np.int64)),
                ("labels", np.arange(8)),
            ],
            {
                "input_ids": "tokens",
                "attention_mask": "mask",
                "token_type_ids": "ignore",
                "labels": "label",
            },
        ),
        # 5. tabular (x, y)
        ([("0", rng.random((8, 20), f32)), ("1", np.arange(8))], {"0": "tabular", "1": "label"}),
        # 6. (ids, mask, y) tuple without names
        (
            [
                ("0", rng.integers(2, 1000, (8, 16))),
                ("1", np.ones((8, 16), np.int64)),
                ("2", np.arange(8)),
            ],
            {"0": "tokens", "1": "mask", "2": "label"},
        ),
        # 7. nested HF-style inputs
        (
            [
                ("inputs.input_ids", rng.integers(0, 50, (4, 8))),
                ("inputs.padding_mask", np.ones((4, 8), bool)),
                ("target", np.arange(4)),
            ],
            {"inputs.input_ids": "tokens", "inputs.padding_mask": "mask", "target": "label"},
        ),
        # 8. vision dict with pixel_values and one-hot labels
        (
            [("pixel_values", rng.random((4, 3, 64, 64), f32)), ("label", np.eye(4, dtype=f32))],
            {"pixel_values": "image", "label": "label"},
        ),
        # 9. (x, one-hot y) tuple
        (
            [("0", rng.random((4, 32, 32, 3), f32)), ("1", np.eye(4, dtype=f32))],
            {"0": "image", "1": "label"},
        ),
        # 10. uint8 raw images
        (
            [("image", rng.integers(0, 255, (4, 64, 64, 3), dtype=np.uint8)), ("y", np.arange(4))],
            {"image": "image", "y": "label"},
        ),
        # 11. causal LM (ids, shifted labels with -100)
        (
            [("0", rng.integers(0, 100, (4, 16))), ("1", np.full((4, 16), -100))],
            {"0": "tokens", "1": "label"},
        ),
        # 12. grayscale 3-D image batch
        (
            [("x", rng.random((4, 28, 28), f32)), ("labels", np.arange(4))],
            {"x": "image", "labels": "label"},
        ),
        # 13. swapped axes still recognized as image
        (
            [("0", rng.random((4, 32, 3, 32), f32)), ("1", np.arange(4))],
            {"0": "image", "1": "label"},
        ),
        # 14. extra index leaf ignored
        (
            [("image", rng.random((4, 3, 8, 8), f32)), ("idx", np.arange(4))],
            {"image": "image", "idx": "ignore"},
        ),
    ],
)
def test_infer_roles(leaves: list, expected: dict[str, str]) -> None:
    assert roles(leaves) == expected


def test_layouts_and_confidence() -> None:
    inf = infer_roles(
        [("0", np.zeros((2, 3, 8, 8), f32)), ("1", np.zeros((2, 8, 8, 3), f32))], log=False
    )
    assert inf.layouts == {"0": "NCHW", "1": "NHWC"}
    assert all(0 < c <= 1 for c in inf.confidence.values())
    assert "0=image NCHW" in inf.describe()


def test_image_layout_edge_cases() -> None:
    assert image_layout((2, 3, 32, 3)) == "NCHW"
    assert image_layout((2, 32, 32, 32)) is None
    assert image_layout((2, 3)) is None


def test_spec_both_directions() -> None:
    leaves = [("0", np.zeros((2, 5), np.int64)), ("1", np.zeros((2, 5), np.int64))]
    assert roles(leaves, {"tokens": "0", "mask": "1"}) == {"0": "tokens", "1": "mask"}
    assert roles(leaves, {"0": "tokens", "1": "ignore"}) == {"0": "tokens", "1": "ignore"}
    assert parse_spec({"label": ["a", "b"]}, ["a", "b"]) == {"a": "label", "b": "label"}


def test_spec_errors_list_available_paths() -> None:
    with pytest.raises(SpecError, match=r"Available paths: \['0', '1'\]"):
        parse_spec({"image": "pixels"}, ["0", "1"])
    with pytest.raises(SpecError, match="Unrecognized"):
        parse_spec({"0": "picture"}, ["0"])


def test_inference_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="dataguard"):
        infer_roles([("0", np.zeros((2, 4), f32))])
    assert "inferred batch roles" in caplog.text
