"""Keras model.fit on MNIST where only the training split is rescaled to [0, 1].

The deliberate bug: ``train_ds`` maps ``x / 255`` but ``val_ds`` forgets it, so validation
sees values up to 255. DataGuard reports ``split_drift`` (value range differs between train
and val) during the first epoch's validation.

Runs on CPU in well under a minute. Uses ``keras.datasets.mnist`` when the download works,
otherwise random MNIST-shaped digits.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

import dataguard as dg


def load() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    try:
        (xt, yt), (xv, yv) = tf.keras.datasets.mnist.load_data()
    except Exception:
        rng = np.random.default_rng(0)
        xt, yt = rng.integers(0, 256, (12000, 28, 28), dtype=np.uint8), rng.integers(0, 10, 12000)
        xv, yv = rng.integers(0, 256, (2000, 28, 28), dtype=np.uint8), rng.integers(0, 10, 2000)
    return (xt[:12000, ..., None], yt[:12000]), (xv[:2000, ..., None], yv[:2000])


def main() -> None:
    tf.keras.utils.set_random_seed(0)
    (xt, yt), (xv, yv) = load()
    train_ds = (
        tf.data.Dataset.from_tensor_slices((xt, yt))
        .shuffle(12000)
        .map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
        .batch(128)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((xv, yv))
        .map(lambda x, y: (tf.cast(x, tf.float32), y))  # BUG: forgot / 255.0
        .batch(256)
    )
    model = tf.keras.Sequential(
        [
            tf.keras.Input((28, 28, 1)),
            tf.keras.layers.Conv2D(16, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(10),
        ]
    )
    model.compile(
        "adam",
        tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    with dg.Session(mode="warn") as session:
        model.fit(
            dg.watch(train_ds, role="train", keras=True, num_classes=10),
            validation_data=dg.watch(val_ds, role="val", keras=True, num_classes=10),
            epochs=2,
            verbose=2,
        )
    assert any(f.check_id == "split_drift" for f in session.findings)


if __name__ == "__main__":
    main()
