"""TensorFlow custom training loop where inputs and labels are shuffled separately.

The deliberate bug: features and labels are two datasets, each shuffled on its own and then
zipped, so every epoch pairs inputs with different labels. Training runs, the loss just never
drops. DataGuard reports ``label_consistency`` in the second epoch, when inputs come back
with different labels.

Runs on CPU in well under a minute with synthetic tabular data.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

import dataguard as dg


def main() -> None:
    tf.keras.utils.set_random_seed(0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 16)).astype(np.float32)
    y = (x[:, :4].sum(axis=1) > 0).astype(np.int64)

    features = tf.data.Dataset.from_tensor_slices(x).shuffle(4000)
    labels = tf.data.Dataset.from_tensor_slices(y).shuffle(4000)  # BUG: shuffled separately
    ds = tf.data.Dataset.zip((features, labels)).batch(64)

    model = tf.keras.Sequential(
        [tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(2)]
    )
    opt = tf.keras.optimizers.Adam(1e-3)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def step(xb: tf.Tensor, yb: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        return loss

    with dg.Session(mode="warn") as session:
        train = dg.watch(ds, role="train", num_classes=2)
        for epoch in range(3):
            losses = [float(step(xb, yb)) for xb, yb in train]
            print(f"epoch {epoch}: loss {np.mean(losses):.3f}")
    assert any(f.check_id == "label_consistency" for f in session.findings)


if __name__ == "__main__":
    main()
