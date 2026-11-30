"""TensorFlow-specific wrapper behaviour, Keras fit and a custom training loop."""

from __future__ import annotations

import numpy as np
import pytest

import dataguard as dg
from dataguard.adapters import adapt
from tests.helpers import codes

pytestmark = pytest.mark.tf

tf = pytest.importorskip("tensorflow")


def silent() -> dg.Session:
    return dg.Session(mode="silent", async_=False, summary_on_exit=False)


def xy(n: int = 64, seed: int = 0) -> tf.data.Dataset:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 20)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(16)


def test_len_and_passthrough() -> None:
    ds = xy()
    watched = dg.watch(ds, session=silent())
    assert len(watched) == 4 and watched.element_spec == ds.element_spec


def test_keras_mode_yields_equal_values() -> None:
    ds = xy()
    keras_ds = dg.watch(ds, keras=True, session=silent())
    assert isinstance(keras_ds, tf.data.Dataset)
    assert keras_ds.element_spec == ds.element_spec
    assert int(keras_ds.cardinality()) == 4
    for (a, b), (c, d) in zip(ds, keras_ds, strict=True):
        np.testing.assert_array_equal(a.numpy(), c.numpy())
        np.testing.assert_array_equal(b.numpy(), d.numpy())


def test_keras_flag_requires_dataset() -> None:
    strategy = tf.distribute.OneDeviceStrategy("/cpu:0")
    dist = strategy.experimental_distribute_dataset(xy())
    with pytest.raises(TypeError):
        dg.watch(dist, keras=True, session=silent())


def test_ragged_and_sparse_adapter() -> None:
    ragged = tf.ragged.constant([[1, 2, 3], [4]], dtype=tf.int64)
    out = adapt({"ids": ragged}, lambda n: np.arange(n))
    leaves = dict(out.leaves)
    assert leaves["ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert leaves["ids.mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    sparse = tf.sparse.from_dense(tf.eye(3))
    out = adapt((sparse, tf.constant([1, 2, 3])), lambda n: np.arange(n))
    assert out.notes and [p for p, _ in out.leaves] == ["1"] and out.batch_size == 3
    half = adapt((tf.ones((4, 2), tf.bfloat16),), lambda n: np.array([1, 3]))
    assert half.leaves[0][1].dtype == np.float32 and half.leaves[0][1].shape == (2, 2)


def test_sparse_leaf_reported_as_info() -> None:
    sp = tf.sparse.from_dense(tf.eye(4))
    ds = tf.data.Dataset.from_tensors((sp, tf.range(4)))
    sess = silent()
    list(dg.watch(ds, session=sess))
    assert ("adapter", "skipped_leaf") in codes(sess)


def test_distributed_dataset_inspects_local_values() -> None:
    strategy = tf.distribute.MirroredStrategy(["/cpu:0"])
    dist = strategy.experimental_distribute_dataset(xy())
    sess = silent()
    watched = dg.watch(dist, session=sess, num_classes=2)
    assert sum(1 for _ in watched) == 4
    assert watched.watcher.roles.roles == {"0": "tabular", "1": "label"}
    assert sess.stats()["inspected"] == 4


def test_custom_loop_end_to_end() -> None:
    tf.keras.utils.set_random_seed(0)
    ds = xy(320)
    sess = dg.Session(mode="warn", summary_on_exit=False)
    watched = dg.watch(ds, session=sess, num_classes=2)
    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(2)]
    )
    opt = tf.keras.optimizers.SGD(0.1)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    losses = []
    for xb, yb in watched:
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        losses.append(float(loss))
    sess.flush()
    assert len(losses) == 20 and losses[-1] < losses[0]
    assert [f for f in sess.findings if f.rank >= 1] == []
    sess.close()


def test_keras_fit_end_to_end() -> None:
    tf.keras.utils.set_random_seed(0)
    sess = dg.Session(mode="warn", summary_on_exit=False)
    train = dg.watch(xy(160), keras=True, session=sess, num_classes=2)
    val = dg.watch(xy(64, seed=1), role="val", keras=True, session=sess, num_classes=2)
    model = tf.keras.Sequential(
        [
            tf.keras.Input((20,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(2),
        ]
    )
    model.compile("sgd", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    hist = model.fit(train, validation_data=val, epochs=2, verbose=0)
    sess.flush()
    assert len(hist.history["loss"]) == 2
    train_w = sess.watchers["train"][0]
    assert train_w.step == 20 and train_w.passes == 2
    assert sess.watchers["val"][0].passes == 2
    assert [f for f in sess.findings if f.rank >= 1] == []
    sess.close()
