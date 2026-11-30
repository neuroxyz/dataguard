"""PyTorch: a small CNN on CIFAR-10 whose validation transform reuses random augmentation.

The deliberate bug: the validation set is built with the *training* transform, which
contains a random horizontal flip. Validation scores then change from one evaluation to the
next. DataGuard reports it as ``val_augmentation`` after the second validation pass.

Runs on CPU in about a minute. Uses torchvision's CIFAR-10 when torchvision is installed and
the download works, otherwise random CIFAR-shaped images.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import dataguard as dg

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def load_images(train: bool, n: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        from torchvision.datasets import CIFAR10

        ds = CIFAR10("data", train=train, download=True)
        return ds.data[:n], np.asarray(ds.targets[:n])
    except Exception:
        rng = np.random.default_rng(0 if train else 1)
        return rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8), rng.integers(0, 10, n)


def train_transform(img: np.ndarray) -> torch.Tensor:
    x = (torch.from_numpy(img).permute(2, 0, 1).float() / 255 - MEAN) / STD
    if torch.rand(()) < 0.5:  # RandomHorizontalFlip
        x = x.flip(-1)
    return x


class Images(Dataset):
    def __init__(self, train: bool, n: int, transform) -> None:  # type: ignore[no-untyped-def]
        self.x, self.y = load_images(train, n)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
        return self.transform(self.x[i]), int(self.y[i])


def main() -> None:
    torch.manual_seed(0)
    train_ds = Images(True, 5000, train_transform)
    val_ds = Images(False, 1000, train_transform)  # BUG: should be a deterministic transform
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 10),
    )
    opt = torch.optim.Adam(model.parameters(), 1e-3)

    with dg.Session(mode="warn") as session:
        train = dg.watch(DataLoader(train_ds, 128, shuffle=True), role="train", num_classes=10)
        val = dg.watch(DataLoader(val_ds, 128), role="val", num_classes=10)
        for epoch in range(2):
            model.train()
            for x, y in train:
                loss = nn.functional.cross_entropy(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                acc = np.mean([(model(x).argmax(1) == y).float().mean().item() for x, y in val])
            print(f"epoch {epoch}: val accuracy {acc:.3f}")
    assert any(f.check_id == "val_augmentation" for f in session.findings)


if __name__ == "__main__":
    main()
