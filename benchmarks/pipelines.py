"""Turn a dataset and a PipelineConfig into native loaders for each framework.

All data manipulation (bugs and quirks) happens here in numpy, identically for every
framework; only the final container differs: a ``torch.utils.data.DataLoader``, a
``tf.data.Dataset`` or a plain Python iterable of ``jax.Array`` batches.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from benchmarks.bugs import PipelineConfig
from benchmarks.data import Data

MASK_TOKEN = 103


class Split:
    """One split of a pipeline. ``set_epoch(e)`` materializes that epoch's arrays."""

    def __init__(
        self,
        name: str,
        x: np.ndarray,
        y: np.ndarray,
        cfg: PipelineConfig,
        data: Data,
        framework: str,
        seed: int,
    ) -> None:
        self.name, self.cfg, self.data, self.framework, self.seed = name, cfg, data, framework, seed
        self.base_x, self.base_y = x, y
        self.epoch = -1
        self.x: Any = None
        self.y: np.ndarray = y
        self.nan_rows = np.zeros(0, np.int64)
        if name == "train" and cfg.nan_fraction:
            rng = np.random.default_rng(seed + 7)
            self.nan_rows = rng.choice(len(x), max(1, int(cfg.nan_fraction * len(x))), False)
        self.set_epoch(0)

    def __len__(self) -> int:
        return len(self.base_y)

    def set_epoch(self, epoch: int) -> None:
        if epoch == self.epoch:
            return
        self.epoch = epoch
        rng = np.random.default_rng(self.seed * 1000 + epoch + (0 if self.name == "train" else 500))
        cfg, kind = self.cfg, self.data.kind
        y = self.base_y
        if self.name == "train" and cfg.labels_shuffled_per_epoch:
            y = rng.permutation(y)
        if kind == "vision":
            x = self._vision(rng)
        elif kind == "text":
            x = self._text(rng)
        else:
            x = self._tabular(rng)
        if self.name == "train" and cfg.mixup and kind != "text":
            perm = rng.permutation(len(y))
            lam = rng.beta(0.4, 0.4, len(y)).astype(np.float32)
            shape = (-1,) + (1,) * (x.ndim - 1)
            x = (lam.reshape(shape) * x + (1 - lam.reshape(shape)) * x[perm]).astype(np.float32)
            onehot = np.eye(self.data.num_classes, dtype=np.float32)[y]
            y = lam[:, None] * onehot + (1 - lam[:, None]) * onehot[perm]
        self.x, self.y = x, y

    def _vision(self, rng: np.random.Generator) -> np.ndarray:
        cfg, train = self.cfg, self.name == "train"
        x = self.base_x
        if (train and cfg.train_augment) or (not train and cfg.val_flip):
            x = flip(x, rng)
        if (train and cfg.train_augment) or (not train and cfg.val_crop):
            x = crop(x, rng)
        out = x.astype(np.float32)
        if cfg.scale_pixels:
            out = out / 255.0
        if not train and cfg.val_bgr:
            out = out[..., ::-1]
        mean, std = self.data.meta["mean"], self.data.meta["std"]
        if cfg.normalize_train if train else cfg.normalize_val:
            out = (out - mean) / std
            if cfg.normalize_twice:
                out = (out - mean) / std
        if train and len(self.nan_rows):
            out = out.copy()
            out[self.nan_rows, 0, 0, 0] = np.nan
        if self.framework == "torch":
            out = out.transpose(0, 3, 1, 2)  # NCHW
            if cfg.swap_layout:
                out = out.transpose(0, 2, 1, 3)  # (B, H, C, W)
        elif cfg.swap_layout:
            out = out.transpose(0, 1, 3, 2)  # (B, H, C, W)
        return np.ascontiguousarray(out, dtype=np.float32)

    def _text(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        cfg = self.cfg
        ids = self.base_x.copy()
        real = ids != 0
        if self.name == "train" and cfg.train_augment:
            special = np.isin(ids, (101, 102))
            drop = real & ~special & (rng.random(ids.shape) < 0.1)
            ids[drop] = MASK_TOKEN
        mask = real.astype(np.int64)
        if cfg.pad_value is not None:
            ids[~real] = cfg.pad_value
        if cfg.padding_side == "mixed":
            rows = np.random.default_rng(self.seed + 11).random(len(ids)) < 0.5
            lengths = real.sum(1)
            for i in np.flatnonzero(rows):
                ids[i] = np.roll(ids[i], ids.shape[1] - lengths[i])
                mask[i] = np.roll(mask[i], ids.shape[1] - lengths[i])
        if cfg.mask == "inverted":
            mask = 1 - mask
        elif cfg.mask == "ones":
            mask = np.ones_like(mask)
        return {"input_ids": ids, "attention_mask": mask}

    def _tabular(self, rng: np.random.Generator) -> np.ndarray:
        cfg, train = self.cfg, self.name == "train"
        x = self.base_x.astype(np.float32)
        if cfg.normalize_train if train else cfg.normalize_val:
            x = (x - self.data.meta["mean"]) / self.data.meta["std"]
        if train and cfg.train_augment:
            x = x + rng.normal(0, 0.1, x.shape).astype(np.float32)
        if train and len(self.nan_rows):
            x = x.copy()
            x[self.nan_rows, 0] = np.nan
        return x.astype(np.float32)

    def batches(self, batch_size: int, shuffle: bool) -> Iterator[Any]:
        """Numpy batches of the current epoch."""
        n = len(self)
        order = np.arange(n)
        if shuffle:
            order = np.random.default_rng(self.seed * 7919 + self.epoch).permutation(n)
        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            yield self.item(idx)

    def item(self, idx: Any) -> Any:
        y = self.y[idx]
        if isinstance(self.x, dict):
            return {**{k: v[idx] for k, v in self.x.items()}, "labels": y}
        return self.x[idx], y


def flip(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly flip NHWC images horizontally with probability 0.5."""
    out = x.copy()
    pick = rng.random(len(x)) < 0.5
    out[pick] = out[pick][:, :, ::-1]
    return out


def crop(x: np.ndarray, rng: np.random.Generator, pad: int = 4) -> np.ndarray:
    """Random crop of NHWC images after reflect padding, like RandomCrop(32, padding=4)."""
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = x.shape[1:3]
    dy, dx = rng.integers(0, 2 * pad + 1, (2, len(x)))
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = padded[i, dy[i] : dy[i] + h, dx[i] : dx[i] + w]
    return out


def prepare(data: Data, cfg: PipelineConfig, seed: int) -> tuple[Data, PipelineConfig]:
    """Apply static, data-level bugs and quirks; returns the modified dataset."""
    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_va, y_va = data.x_train, data.y_train.copy(), data.x_val.copy(), data.y_val
    if cfg.imbalance:
        x_tr, y_tr = _imbalance(x_tr, y_tr, cfg.imbalance, rng)
        x_va, y_va = _imbalance(x_va, y_va, cfg.imbalance, rng)
        x_va = x_va.copy()
    if cfg.overlap_exact or cfg.overlap_near:
        frac = cfg.overlap_exact or cfg.overlap_near
        k = int(frac * len(x_va))
        src = rng.choice(len(x_tr), k, replace=False)
        copies = x_tr[src].copy()
        if cfg.overlap_near:
            copies = _perturb(copies, data.kind, rng, data)
        x_va[:k] = copies
    if cfg.labels_permuted_once:
        y_tr = rng.permutation(y_tr)
    if cfg.label_out_of_range:
        bad = rng.choice(len(y_tr), max(1, int(cfg.label_out_of_range * len(y_tr))), False)
        y_tr[bad] = data.num_classes
    if cfg.sort_train_by_label:
        order = np.argsort(y_tr, kind="stable")
        x_tr, y_tr = x_tr[order], y_tr[order]
    new = Data(data.kind, data.source, x_tr, y_tr, x_va, y_va, data.num_classes, data.meta)
    return new, cfg


def _imbalance(x: np.ndarray, y: np.ndarray, frac0: float, rng: np.random.Generator):
    zero = np.flatnonzero(y == 0)
    rest = np.flatnonzero(y != 0)
    n_rest = int(len(zero) * (1 - frac0) / frac0)
    keep = np.concatenate([zero, rng.choice(rest, min(n_rest, len(rest)), replace=False)])
    keep = rng.permutation(keep)
    return x[keep], y[keep]


def _perturb(x: np.ndarray, kind: str, rng: np.random.Generator, data: Data) -> np.ndarray:
    if kind == "vision":
        noisy = x.astype(np.float32) + rng.normal(0, 4.0, x.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "text":
        out = x.copy()
        last = (out != 0).sum(1) - 2  # token before [SEP]
        out[np.arange(len(out)), np.maximum(last, 1)] = rng.integers(2000, 29000, len(out))
        return out
    return (x + rng.normal(0, 0.01, x.shape) * data.meta["std"]).astype(np.float32)


# ----------------------------------------------------------------------------- loaders


def torch_loader(split: Split, batch_size: int, shuffle: bool, seed: int) -> Any:
    import torch
    from torch.utils.data import DataLoader, Dataset

    class EpochDataset(Dataset):
        def __len__(self) -> int:
            return len(split)

        def __getitem__(self, i: int) -> Any:
            return split.item(i)

        def set_epoch(self, epoch: int) -> None:
            split.set_epoch(epoch)

    g = torch.Generator().manual_seed(seed)
    return DataLoader(EpochDataset(), batch_size=batch_size, shuffle=shuffle, generator=g)


def tf_dataset(split: Split, batch_size: int, shuffle: bool) -> Any:
    import tensorflow as tf

    first = split.item(np.arange(2))

    def spec(a: np.ndarray) -> Any:
        return tf.TensorSpec((None, *a.shape[1:]), tf.as_dtype(a.dtype))

    sig = (
        {k: spec(v) for k, v in first.items()}
        if isinstance(first, dict)
        else tuple(spec(a) for a in first)
    )

    def gen() -> Iterator[Any]:
        yield from split.batches(batch_size, shuffle)

    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    n = -(-len(split) // batch_size)
    return ds.apply(tf.data.experimental.assert_cardinality(n))


class JaxIterable:
    """Re-iterable source of jax.Array batches; the JAX equivalent of a DataLoader."""

    def __init__(self, split: Split, batch_size: int, shuffle: bool) -> None:
        self.split, self.batch_size, self.shuffle = split, batch_size, shuffle

    def __len__(self) -> int:
        return -(-len(self.split) // self.batch_size)

    def __iter__(self) -> Iterator[Any]:
        import jax.numpy as jnp

        for b in self.split.batches(self.batch_size, self.shuffle):
            if isinstance(b, dict):
                yield {k: jnp.asarray(v) for k, v in b.items()}
            else:
                yield tuple(jnp.asarray(v) for v in b)


def build(data: Data, cfg: PipelineConfig, framework: str, batch_size: int, seed: int):
    """Return ``(train_split, val_split, train_loader, val_loader)`` for a framework."""
    data, cfg = prepare(data, cfg, seed)
    train = Split("train", data.x_train, data.y_train, cfg, data, framework, seed)
    val = Split("val", data.x_val, data.y_val, cfg, data, framework, seed)
    if framework == "torch":
        return (
            train,
            val,
            torch_loader(train, batch_size, cfg.train_shuffle, seed),
            torch_loader(val, batch_size, False, seed),
        )
    if framework == "tf":
        return (
            train,
            val,
            tf_dataset(train, batch_size, cfg.train_shuffle),
            tf_dataset(val, batch_size, False),
        )
    return (
        train,
        val,
        JaxIterable(train, batch_size, cfg.train_shuffle),
        JaxIterable(val, batch_size, False),
    )
