"""Benchmark datasets, downloaded once and cached under benchmarks/.cache.

* vision: CIFAR-10 train/val subsets (uint8 NHWC images).
* text: AG News subsets tokenized with the bert-base-uncased tokenizer at max length 128.
* tabular: a synthetic 20-feature, 5-class problem built with numpy.

When a download fails, a synthetic dataset of the same shapes is used instead and the
``source`` field says so, so results never silently mix real and synthetic data.
"""

from __future__ import annotations

import csv
import logging
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("benchmarks")

CACHE = Path(__file__).resolve().parent / ".cache"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
AG_NEWS_URLS = {
    "train": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "test": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
}
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], np.float32)
MAX_LEN = 128


@dataclass
class Data:
    """A train/val split plus what the pipelines need to know about it."""

    kind: str
    source: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    num_classes: int
    meta: dict[str, Any] = field(default_factory=dict)


def _download(url: str, target: Path) -> Path:
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dataguard-benchmark"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.rename(target)
    return target


def _subset(x: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(len(x))[:n]
    return x[idx], y[idx]


def load_cifar(n_train: int, n_val: int, seed: int = 0) -> Data:
    """CIFAR-10 subsets as uint8 NHWC arrays; synthetic fallback on failure."""
    cached = CACHE / "cifar10.npz"
    try:
        if not cached.exists():
            archive = _download(CIFAR_URL, CACHE / "cifar-10-python.tar.gz")
            xs, _ys = [], []
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    if "data_batch" in member.name or "test_batch" in member.name:
                        f = tar.extractfile(member)
                        assert f is not None
                        # The official archive is a pickle of plain arrays and lists.
                        d = pickle.load(f, encoding="bytes")
                        xs.append((member.name, d[b"data"], d[b"labels"]))
            train = [t for t in xs if "data_batch" in t[0]]
            test = [t for t in xs if "test_batch" in t[0]]
            x_tr = np.concatenate([t[1] for t in train]).reshape(-1, 3, 32, 32)
            y_tr = np.concatenate([np.asarray(t[2]) for t in train])
            x_te = np.concatenate([t[1] for t in test]).reshape(-1, 3, 32, 32)
            y_te = np.concatenate([np.asarray(t[2]) for t in test])
            np.savez_compressed(
                cached,
                x_train=x_tr.transpose(0, 2, 3, 1),
                y_train=y_tr,
                x_test=x_te.transpose(0, 2, 3, 1),
                y_test=y_te,
            )
        z = np.load(cached)
        x_tr, y_tr = _subset(z["x_train"], z["y_train"], n_train, seed)
        x_va, y_va = _subset(z["x_test"], z["y_test"], n_val, seed + 1)
        source = "CIFAR-10"
    except Exception as exc:
        log.warning("CIFAR-10 unavailable (%s); using synthetic images", exc)
        x_tr, y_tr = _synthetic_images(n_train, seed)
        x_va, y_va = _synthetic_images(n_val, seed + 1)
        source = "synthetic (CIFAR-10 download failed)"
    return Data(
        "vision",
        source,
        x_tr,
        y_tr.astype(np.int64),
        x_va,
        y_va.astype(np.int64),
        10,
        {"mean": CIFAR_MEAN, "std": CIFAR_STD},
    )


def _synthetic_images(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    base = rng.normal(0, 1, (n, 4, 4, 1)) + 0.4 * rng.normal(0, 1, (n, 4, 4, 3))
    base += (y[:, None, None, None] / 10.0 - 0.5) * np.array([1.0, 0.0, -1.0])
    img = np.kron(base, np.ones((1, 8, 8, 1)))
    img = np.clip(128 + 40 * img + rng.normal(0, 8, img.shape), 0, 255)
    return img.astype(np.uint8), y


def _tokenizer() -> Any:
    from tokenizers import Tokenizer

    path = CACHE / "bert-base-uncased-tokenizer.json"
    if path.exists():
        tok = Tokenizer.from_file(str(path))
    else:
        tok = Tokenizer.from_pretrained("bert-base-uncased")
        path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(path))
    tok.enable_truncation(MAX_LEN)
    tok.enable_padding(length=MAX_LEN, pad_id=0, pad_token="[PAD]")
    return tok


def _read_ag(split: str) -> tuple[list[str], np.ndarray]:
    path = _download(AG_NEWS_URLS[split], CACHE / f"ag_news_{split}.csv")
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            labels.append(int(row[0]) - 1)
            texts.append(f"{row[1]} {row[2]}".replace("\\", " "))
    return texts, np.asarray(labels, np.int64)


def load_ag_news(n_train: int, n_val: int, seed: int = 0) -> Data:
    """AG News token ids (bert-base-uncased, length 128); synthetic fallback on failure."""
    try:
        cached = CACHE / f"ag_news_tok_{MAX_LEN}.npz"
        if not cached.exists():
            tok = _tokenizer()
            arrays = {}
            for split in ("train", "test"):
                texts, labels = _read_ag(split)
                enc = tok.encode_batch(texts)
                arrays[f"x_{split}"] = np.asarray([e.ids for e in enc], np.int32)
                arrays[f"y_{split}"] = labels
            np.savez_compressed(cached, **arrays)
        z = np.load(cached)
        x_tr, y_tr = _subset(z["x_train"], z["y_train"], n_train, seed)
        x_va, y_va = _subset(z["x_test"], z["y_test"], n_val, seed + 1)
        source = "AG News (bert-base-uncased tokenizer)"
    except Exception as exc:
        log.warning("AG News or tokenizer unavailable (%s); using synthetic text", exc)
        x_tr, y_tr = _synthetic_text(n_train, seed)
        x_va, y_va = _synthetic_text(n_val, seed + 1)
        source = "synthetic (AG News or tokenizer download failed)"
    return Data(
        "text",
        source,
        x_tr.astype(np.int64),
        y_tr,
        x_va.astype(np.int64),
        y_va,
        4,
        {"vocab_size": 30522, "pad_id": 0, "cls_id": 101, "sep_id": 102, "unk_id": 100},
    )


def _synthetic_text(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    x = np.zeros((n, MAX_LEN), np.int64)
    for i, length in enumerate(rng.integers(20, MAX_LEN - 1, n)):
        words = rng.integers(1000, 30000, length)
        topic = rng.random(length) < 0.2
        words[topic] = 2000 + 50 * y[i] + rng.integers(0, 50, int(topic.sum()))
        x[i, 0], x[i, 1 : length + 1], x[i, length + 1] = 101, words[: MAX_LEN - 2][:length], 102
    return x, y


def load_tabular(n_train: int, n_val: int, seed: int = 0) -> Data:
    """Synthetic 20-feature, 5-class data (raw features; the pipeline standardizes them)."""
    rng = np.random.default_rng(1234)
    centers = rng.normal(0, 1.5, (5, 20))
    scale = rng.uniform(1, 50, 20)
    offset = rng.uniform(-100, 100, 20)

    def make(n: int, s: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(s)
        y = r.integers(0, 5, n)
        x = centers[y] + r.normal(0, 1.5, (n, 20))
        return (x * scale + offset).astype(np.float32), y.astype(np.int64)

    x_tr, y_tr = make(n_train, seed)
    x_va, y_va = make(n_val, seed + 1)
    mean, std = x_tr.mean(0), x_tr.std(0)
    return Data(
        "tabular", "synthetic (numpy)", x_tr, y_tr, x_va, y_va, 5, {"mean": mean, "std": std}
    )


def load(kind: str, n_train: int, n_val: int, seed: int = 0) -> Data:
    """Load one benchmark dataset by kind: ``vision``, ``text`` or ``tabular``."""
    return {"vision": load_cifar, "text": load_ag_news, "tabular": load_tabular}[kind](
        n_train, n_val, seed
    )


def _main() -> None:  # pragma: no cover - convenience for warming the cache
    logging.basicConfig(level=logging.INFO)
    for kind in ("vision", "text", "tabular"):
        d = load(kind, 100, 100)
        print(kind, d.source, d.x_train.shape)


if __name__ == "__main__":
    _main()
