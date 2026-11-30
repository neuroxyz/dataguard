"""JAX + Flax MLP on MNIST-shaped data where pixels are converted to float but not scaled.

The deliberate bug: ``x.astype(jnp.float32)`` without ``/ 255``. DataGuard reports
``normalization`` (pixels are not scaled) within the first few batches.

Runs on CPU in well under a minute. Uses MNIST from ``keras.datasets`` when TensorFlow is
installed and the download works, otherwise random MNIST-shaped digits.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

import dataguard as dg


def load() -> tuple[np.ndarray, np.ndarray]:
    try:
        import tensorflow as tf

        (x, y), _ = tf.keras.datasets.mnist.load_data()
        return x[:10000], y[:10000]
    except Exception:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, (10000, 28, 28), dtype=np.uint8), rng.integers(0, 10, 10000)


class Batches:
    """A minimal re-iterable loader yielding (images, labels) pytrees."""

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> None:
        self.x, self.y, self.batch_size = x, y, batch_size
        self.rng = np.random.default_rng(0)

    def __iter__(self):  # type: ignore[no-untyped-def]
        order = self.rng.permutation(len(self.x))
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            images = jnp.asarray(self.x[idx]).astype(jnp.float32)  # BUG: missing / 255.0
            yield {"image": images[:, None], "label": jnp.asarray(self.y[idx])}


class MLP(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = x.reshape(len(x), -1)
        return nn.Dense(10)(nn.relu(nn.Dense(128)(x)))


def main() -> None:
    x, y = load()
    model = MLP()
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 1, 28, 28)))
    tx = optax.adam(1e-3)
    opt_state = tx.init(params)

    @jax.jit
    def step(params, opt_state, batch):  # type: ignore[no-untyped-def]
        def loss_fn(p):  # type: ignore[no-untyped-def]
            logits = model.apply(p, batch["image"])
            return optax.softmax_cross_entropy_with_integer_labels(logits, batch["label"]).mean()

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, loss

    with dg.Session(mode="warn") as session:
        train = dg.watch(Batches(x, y, 128), role="train", num_classes=10)
        for epoch in range(2):
            for batch in train:
                params, opt_state, loss = step(params, opt_state, batch)
            print(f"epoch {epoch}: loss {float(loss):.3f}")
    assert any(f.check_id == "normalization" for f in session.findings)


if __name__ == "__main__":
    main()
