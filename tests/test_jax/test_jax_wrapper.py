"""JAX-specific wrapper behaviour: iterator semantics, pytrees, sharding, training."""

from __future__ import annotations

from collections import namedtuple

import numpy as np
import pytest

import dataguard as dg
from dataguard.adapters import adapt
from dataguard.adapters.jax import local_array, tree_leaves_with_paths
from tests.helpers import codes

pytestmark = pytest.mark.jax

jax = pytest.importorskip("jax")
jnp = jax.numpy

Batch = namedtuple("Batch", ["image", "label"])


def silent() -> dg.Session:
    return dg.Session(mode="silent", async_=False, summary_on_exit=False)


def batches(n: int = 4) -> list[dict]:
    key = jax.random.PRNGKey(0)
    return [
        {"x": jax.random.normal(jax.random.fold_in(key, i), (8, 20)), "y": jnp.arange(8) % 2}
        for i in range(n)
    ]


def test_iterator_stays_iterator() -> None:
    src = batches()
    watched = dg.watch(iter(src), session=silent())
    assert iter(watched) is watched
    assert next(watched) is src[0]
    assert [b is s for b, s in zip(watched, src[1:], strict=True)] == [True] * 3
    with pytest.raises(StopIteration):
        next(watched)


def test_iterable_is_reiterable() -> None:
    src = batches()
    watched = dg.watch(src, session=silent())
    assert list(watched) == src and list(watched) == src
    assert watched.watcher.passes == 2


def test_generator_and_numpy_iterator() -> None:
    def gen():  # type: ignore[no-untyped-def]
        yield from batches(3)

    watched = dg.watch(gen(), session=silent())
    assert sum(1 for _ in watched) == 3


def test_tree_paths() -> None:
    tree = {"b": Batch(jnp.zeros((2, 3, 4, 4)), jnp.zeros(2)), "a": [jnp.ones(2), None]}
    paths = [p for p, _ in tree_leaves_with_paths(tree)]
    assert paths == ["a.0", "b.image", "b.label"]
    assert tree_leaves_with_paths(jnp.zeros(2))[0][0] == "batch"


def test_sharded_array_reads_addressable_shards() -> None:
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two virtual CPU devices")
    mesh = jax.sharding.Mesh(np.array(devices[:2]), ("data",))
    spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    x = jax.device_put(jnp.arange(16.0).reshape(8, 2), spec)
    assert len(x.addressable_shards) == 2
    np.testing.assert_array_equal(local_array(x), np.arange(16.0).reshape(8, 2))
    replicated = jax.device_put(
        jnp.arange(4.0), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    )
    np.testing.assert_array_equal(local_array(replicated), np.arange(4.0))
    cols = jax.device_put(
        jnp.arange(16.0).reshape(2, 8),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "data")),
    )
    assert local_array(cols).shape == (2, 4)
    out = adapt((x,), lambda n: np.array([1, 2]))
    np.testing.assert_array_equal(out.leaves[0][1], [[2.0, 3.0], [4.0, 5.0]])


def test_bfloat16_upcast() -> None:
    out = adapt((jnp.ones((4, 2), jnp.bfloat16),), lambda n: np.arange(n))
    assert out.leaves[0][1].dtype == np.float32


def test_non_zero_process_does_not_report(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    sess = silent()
    list(dg.watch([(jnp.zeros((0, 3)), jnp.zeros(0))], session=sess))
    assert not sess.reporter.enabled
    assert ("empty_batch", "empty_batch") in codes(sess)


def test_end_to_end_training() -> None:
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (320, 20))
    y = (x[:, 0] > 0).astype(jnp.int32)
    data = [{"x": x[i : i + 16], "y": y[i : i + 16]} for i in range(0, 320, 16)]
    k1, k2 = jax.random.split(key)
    params = {
        "w1": jax.random.normal(k1, (20, 16)) * 0.2,
        "b1": jnp.zeros(16),
        "w2": jax.random.normal(k2, (16, 2)) * 0.2,
        "b2": jnp.zeros(2),
    }

    def loss_fn(p, b):  # type: ignore[no-untyped-def]
        h = jax.nn.relu(b["x"] @ p["w1"] + p["b1"])
        logits = h @ p["w2"] + p["b2"]
        return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(len(b["y"])), b["y"]])

    @jax.jit
    def step(p, b):  # type: ignore[no-untyped-def]
        loss, grads = jax.value_and_grad(loss_fn)(p, b)
        return jax.tree_util.tree_map(lambda a, g: a - 0.1 * g, p, grads), loss

    sess = dg.Session(mode="warn", summary_on_exit=False)
    losses = []
    for batch in dg.watch(data, session=sess, num_classes=2):
        params, loss = step(params, batch)
        losses.append(float(loss))
    sess.flush()
    assert len(losses) == 20 and losses[-1] < losses[0]
    assert sess.watchers["train"][0].roles.roles == {"x": "tabular", "y": "label"}
    assert [f for f in sess.findings if f.rank >= 1] == []
    sess.close()
