"""Flattening of nested batches and BatchView accessors."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from dataguard.core.batchview import BatchView, Leaf, flatten_batch

Pair = namedtuple("Pair", ["x", "y"])


@dataclass
class Sample:
    pixels: np.ndarray
    meta: dict


def test_flatten_tuple_and_dict() -> None:
    a, b = np.zeros(2), np.ones(2)
    assert flatten_batch((a, b)) == [("0", a), ("1", b)]
    out = flatten_batch({"inputs": {"input_ids": a, "attention_mask": b}, "labels": a})
    assert [p for p, _ in out] == ["inputs.input_ids", "inputs.attention_mask", "labels"]


def test_flatten_namedtuple_dataclass_and_nesting() -> None:
    a = np.arange(3)
    out = flatten_batch([Pair(a, a), Sample(a, {"k": a, "none": None})])
    assert [p for p, _ in out] == ["0.x", "0.y", "1.pixels", "1.meta.k"]
    assert all(v is a for _, v in out)


def test_flatten_single_leaf_and_none() -> None:
    a = np.zeros(1)
    assert flatten_batch(a) == [("batch", a)]
    assert flatten_batch(None) == []


def test_batchview_accessors() -> None:
    img = Leaf("0", np.zeros((2, 3, 4, 4), np.float32), role="image", layout="NCHW")
    lab = Leaf("1", np.zeros(2, np.int64), role="label")
    tok = Leaf("ids", np.zeros((2, 5), np.int64), role="tokens")
    msk = Leaf("mask", np.ones((2, 5), np.int64), role="mask")
    tab = Leaf("feat", np.zeros((2, 3), np.float32), role="tabular")
    view = BatchView([img, lab, tok, msk, tab], split="val", epoch=2)
    assert view.images() == [img]
    assert view.labels() == [lab]
    assert view.tokens() == [tok]
    assert view.masks() == [msk]
    assert view.tabular() == [tab]
    assert view.leaf("1") is lab and view.leaf("nope") is None
    assert view.primary_input() is img
    assert view.num_items == 2 and view.pass_index == 2
    assert img.is_float and not img.is_integer and lab.is_integer
    assert img.channel_axis == 1
    assert Leaf("x", np.zeros((1, 4, 4, 3)), layout="NHWC").channel_axis == 3
    assert Leaf("x", np.zeros(1)).channel_axis is None
    assert BatchView([]).num_items == 0 and BatchView([]).primary_input() is None


# Keys avoid "." so distinct structures cannot produce the same dotted path.
_keys = st.text(alphabet="abcdefgh_", min_size=1, max_size=4)
_leaf = st.integers().map(lambda i: np.array([i]))
_tree = st.recursive(
    _leaf,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.tuples(children, children),
        st.dictionaries(_keys, children, max_size=4),
    ),
    max_leaves=20,
)


def _count_leaves(obj: object) -> int:
    if isinstance(obj, (list, tuple)):
        return sum(_count_leaves(o) for o in obj)
    if isinstance(obj, dict):
        return sum(_count_leaves(o) for o in obj.values())
    return 1


@given(_tree)
def test_flatten_preserves_every_leaf(tree: object) -> None:
    out = flatten_batch(tree)
    assert len(out) == _count_leaves(tree)
    paths = [p for p, _ in out]
    assert len(set(paths)) == len(paths)
    assert all(isinstance(v, np.ndarray) for _, v in out)


@given(_tree)
def test_flatten_paths_resolve_to_leaves(tree: object) -> None:
    for path, value in flatten_batch(tree):
        node = tree
        if path != "batch":
            for part in path.split("."):
                node = node[part] if isinstance(node, dict) else node[int(part)]
        assert node is value
