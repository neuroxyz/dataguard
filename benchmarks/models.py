"""Small models and training steps for each framework.

Vision: a ResNet-8-style CNN. Text: one transformer encoder layer with masked mean pooling.
Tabular: a two-layer MLP. Labels are clamped into range and token ids into the vocabulary
inside the step, the way out-of-range values silently wrap or clamp on many accelerators,
so injected bugs degrade training instead of crashing it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EMBED = 64


class Trainer:
    """Common interface: ``train_step(batch) -> loss`` and ``eval_step(batch)``."""

    def train_step(self, batch: Any) -> float:
        raise NotImplementedError

    def eval_step(self, batch: Any) -> None:
        raise NotImplementedError


def make_trainer(framework: str, kind: str, num_classes: int, vocab: int, seed: int) -> Trainer:
    """Build the trainer for a framework and dataset kind."""
    cls = {"torch": TorchTrainer, "tf": TFTrainer, "jax": JaxTrainer}[framework]
    return cls(kind, num_classes, vocab, seed)


# ---------------------------------------------------------------------------- PyTorch


class TorchTrainer(Trainer):
    def __init__(self, kind: str, num_classes: int, vocab: int, seed: int) -> None:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        self.torch, self.kind, self.k, self.vocab = torch, kind, num_classes, vocab

        class Block(nn.Module):
            def __init__(self, cin: int, cout: int) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(cin, cout, 3, 2, 1, bias=False)
                self.bn1 = nn.BatchNorm2d(cout)
                self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
                self.bn2 = nn.BatchNorm2d(cout)
                self.skip = nn.Conv2d(cin, cout, 1, 2, bias=False)

            def forward(self, x: Any) -> Any:
                h = torch.relu(self.bn1(self.conv1(x)))
                return torch.relu(self.bn2(self.conv2(h)) + self.skip(x))

        class Vision(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()
                )
                self.blocks = nn.Sequential(Block(16, 32), Block(32, 64))
                self.fc = nn.Linear(64, num_classes)

            def forward(self, x: Any) -> Any:
                # reshape (not permute) is how a layout bug slips through silently
                x = x.reshape(len(x), 3, 32, 32)
                return self.fc(self.blocks(self.stem(x)).mean(dim=(2, 3)))

        class Text(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, EMBED)
                self.pos = nn.Parameter(torch.zeros(1, 128, EMBED))
                self.enc = nn.TransformerEncoderLayer(EMBED, 2, 128, batch_first=True, dropout=0.0)
                self.fc = nn.Linear(EMBED, num_classes)

            def forward(self, ids: Any, mask: Any) -> Any:
                ids = ids.clamp(0, vocab - 1)
                keep = mask.bool()
                keep = keep | ~keep.any(dim=1, keepdim=True)  # all-masked rows attend to all
                h = self.enc(
                    self.emb(ids) + self.pos[:, : ids.shape[1]], src_key_padding_mask=~keep
                )
                w = keep.unsqueeze(-1).float()
                return self.fc((h * w).sum(1) / w.sum(1).clamp(min=1))

        class Tabular(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(20, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, num_classes),
                )

            def forward(self, x: Any) -> Any:
                return self.net(x)

        self.model = {"vision": Vision, "text": Text, "tabular": Tabular}[kind]()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def _forward(self, batch: Any) -> tuple[Any, Any]:
        if isinstance(batch, dict):
            return self.model(batch["input_ids"], batch["attention_mask"]), batch["labels"]
        x, y = batch
        return self.model(x), y

    def _loss(self, logits: Any, y: Any) -> Any:
        f = self.torch.nn.functional
        if y.dim() == 2:
            return -(y * f.log_softmax(logits, -1)).sum(-1).mean()
        return f.cross_entropy(logits, y.long().clamp(0, self.k - 1))

    def train_step(self, batch: Any) -> float:
        self.model.train()
        logits, y = self._forward(batch)
        loss = self._loss(logits, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    def eval_step(self, batch: Any) -> None:
        self.model.eval()
        with self.torch.no_grad():
            self._forward(batch)


# ------------------------------------------------------------------------- TensorFlow


class TFTrainer(Trainer):
    def __init__(self, kind: str, num_classes: int, vocab: int, seed: int) -> None:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        self.tf, self.k = tf, num_classes
        L = tf.keras.layers
        if kind == "vision":
            inp = tf.keras.Input((None, None, None))
            x = L.Reshape((32, 32, 3))(inp)
            x = L.Conv2D(16, 3, padding="same", use_bias=False)(x)
            x = L.ReLU()(L.BatchNormalization()(x))
            for c in (32, 64):
                h = L.Conv2D(c, 3, 2, padding="same", use_bias=False)(x)
                h = L.ReLU()(L.BatchNormalization()(h))
                h = L.BatchNormalization()(L.Conv2D(c, 3, padding="same", use_bias=False)(h))
                x = L.ReLU()(h + L.Conv2D(c, 1, 2, use_bias=False)(x))
            out = L.Dense(num_classes)(L.GlobalAveragePooling2D()(x))
            self.model = tf.keras.Model(inp, out)
        elif kind == "text":

            class Text(tf.keras.Model):
                def __init__(self) -> None:
                    super().__init__()
                    self.emb = L.Embedding(vocab, EMBED)
                    self.pos = L.Embedding(128, EMBED)
                    self.att = L.MultiHeadAttention(2, EMBED // 2)
                    self.ln1, self.ln2 = L.LayerNormalization(), L.LayerNormalization()
                    self.ff1, self.ff2 = L.Dense(128, "relu"), L.Dense(EMBED)
                    self.out = L.Dense(num_classes)

                def call(self, inputs: Any, training: bool = False) -> Any:
                    ids, mask = inputs
                    keep = tf.cast(mask, tf.bool)
                    keep = tf.logical_or(keep, tf.logical_not(tf.reduce_any(keep, 1, True)))
                    h = self.emb(tf.clip_by_value(ids, 0, vocab - 1))
                    h = h + self.pos(tf.range(tf.shape(ids)[1]))
                    h = self.ln1(h + self.att(h, h, attention_mask=keep[:, None, :]))
                    h = self.ln2(h + self.ff2(self.ff1(h)))
                    w = tf.cast(keep, tf.float32)[..., None]
                    return self.out(tf.reduce_sum(h * w, 1) / tf.maximum(tf.reduce_sum(w, 1), 1.0))

            self.model = Text()
        else:
            inp = tf.keras.Input((20,))
            h = L.Dense(64, "relu")(L.Dense(64, "relu")(inp))
            self.model = tf.keras.Model(inp, L.Dense(num_classes)(h))
        self.opt = tf.keras.optimizers.Adam(1e-3)

        @tf.function(reduce_retracing=True)
        def step(x: Any, y: Any) -> Any:
            with tf.GradientTape() as tape:
                loss = self._loss(self.model(x, training=True), y)
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.opt.apply_gradients(zip(grads, self.model.trainable_variables, strict=True))
            return loss

        @tf.function(reduce_retracing=True)
        def infer(x: Any) -> Any:
            return self.model(x, training=False)

        self._step, self._infer = step, infer

    def _loss(self, logits: Any, y: Any) -> Any:
        tf = self.tf
        if y.shape.rank == 2:
            return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(y, logits))
        y = tf.clip_by_value(tf.cast(y, tf.int64), 0, self.k - 1)
        return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(y, logits))

    @staticmethod
    def _split(batch: Any) -> tuple[Any, Any]:
        if isinstance(batch, dict):
            return [batch["input_ids"], batch["attention_mask"]], batch["labels"]
        return batch[0], batch[1]

    def train_step(self, batch: Any) -> float:
        x, y = self._split(batch)
        return float(self._step(x, y))

    def eval_step(self, batch: Any) -> None:
        self._infer(self._split(batch)[0])


# -------------------------------------------------------------------------------- JAX


class JaxTrainer(Trainer):
    def __init__(self, kind: str, num_classes: int, vocab: int, seed: int) -> None:
        import jax
        import jax.numpy as jnp
        import optax
        from flax import linen as nn

        self.jax, self.jnp, self.k = jax, jnp, num_classes

        class Vision(nn.Module):
            @nn.compact
            def __call__(self, x: Any, train: bool) -> Any:
                x = x.reshape(x.shape[0], 32, 32, 3)
                x = nn.relu(nn.BatchNorm(not train)(nn.Conv(16, (3, 3), use_bias=False)(x)))
                for c in (32, 64):
                    h = nn.Conv(c, (3, 3), (2, 2), use_bias=False)(x)
                    h = nn.relu(nn.BatchNorm(not train)(h))
                    h = nn.BatchNorm(not train)(nn.Conv(c, (3, 3), use_bias=False)(h))
                    x = nn.relu(h + nn.Conv(c, (1, 1), (2, 2), use_bias=False)(x))
                return nn.Dense(num_classes)(x.mean(axis=(1, 2)))

        class Text(nn.Module):
            @nn.compact
            def __call__(self, ids: Any, mask: Any, train: bool) -> Any:
                keep = mask.astype(bool)
                keep = keep | ~keep.any(axis=1, keepdims=True)
                h = nn.Embed(vocab, EMBED)(jnp.clip(ids, 0, vocab - 1))
                h = h + self.param("pos", nn.initializers.zeros, (128, EMBED))[: ids.shape[1]]
                att = nn.MultiHeadDotProductAttention(2)(h, h, mask=keep[:, None, None, :])
                h = nn.LayerNorm()(h + att)
                h = nn.LayerNorm()(h + nn.Dense(EMBED)(nn.relu(nn.Dense(128)(h))))
                w = keep[..., None].astype(jnp.float32)
                return nn.Dense(num_classes)((h * w).sum(1) / jnp.maximum(w.sum(1), 1.0))

        class Tabular(nn.Module):
            @nn.compact
            def __call__(self, x: Any, train: bool) -> Any:
                h = nn.relu(nn.Dense(64)(nn.relu(nn.Dense(64)(x))))
                return nn.Dense(num_classes)(h)

        self.kind = kind
        self.model = {"vision": Vision, "text": Text, "tabular": Tabular}[kind]()
        key = jax.random.PRNGKey(seed)
        if kind == "vision":
            dummy: tuple[Any, ...] = (jnp.zeros((2, 32, 32, 3)),)
        elif kind == "text":
            dummy = (jnp.zeros((2, 128), jnp.int32), jnp.ones((2, 128), jnp.int32))
        else:
            dummy = (jnp.zeros((2, 20)),)
        variables = self.model.init(key, *dummy, train=False)
        self.params = variables["params"]
        self.extra = {k: v for k, v in variables.items() if k != "params"}
        self.tx = optax.adam(1e-3)
        self.opt_state = self.tx.init(self.params)
        model, tx, k = self.model, self.tx, num_classes

        def loss_fn(params: Any, extra: Any, xs: Any, y: Any) -> Any:
            out, updates = model.apply(
                {"params": params, **extra}, *xs, train=True, mutable=list(extra)
            )
            logp = jax.nn.log_softmax(out)
            if y.ndim == 2:
                loss = -(y * logp).sum(-1).mean()
            else:
                yy = jnp.clip(y.astype(jnp.int32), 0, k - 1)
                loss = -jnp.take_along_axis(logp, yy[:, None], 1).mean()
            return loss, updates

        @jax.jit
        def step(params: Any, extra: Any, opt_state: Any, xs: Any, y: Any) -> Any:
            (loss, updates), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, extra, xs, y)
            upd, opt_state = tx.update(grads, opt_state, params)
            return optax.apply_updates(params, upd), {**extra, **updates}, opt_state, loss

        @jax.jit
        def infer(params: Any, extra: Any, xs: Any) -> Any:
            return model.apply({"params": params, **extra}, *xs, train=False)

        self._step, self._infer = step, infer

    @staticmethod
    def _split(batch: Any) -> tuple[tuple[Any, ...], Any]:
        if isinstance(batch, dict):
            return (batch["input_ids"], batch["attention_mask"]), batch["labels"]
        return (batch[0],), batch[1]

    def train_step(self, batch: Any) -> float:
        xs, y = self._split(batch)
        self.params, self.extra, self.opt_state, loss = self._step(
            self.params, self.extra, self.opt_state, xs, y
        )
        return float(loss)

    def eval_step(self, batch: Any) -> None:
        xs, _ = self._split(batch)
        self._infer(self.params, self.extra, xs).block_until_ready()


def loss_is_finite(losses: list[float]) -> bool:
    """Whether every recorded loss is finite."""
    return bool(np.all(np.isfinite(losses)))
