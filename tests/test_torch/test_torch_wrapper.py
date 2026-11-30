"""PyTorch-specific wrapper behaviour and an end-to-end training loop."""

from __future__ import annotations

import numpy as np
import pytest

import dataguard as dg
from dataguard.adapters import adapt
from tests.helpers import codes

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")
from torch.utils.data import (  # noqa: E402
    DataLoader,
    DistributedSampler,
    IterableDataset,
    TensorDataset,
)


def silent() -> dg.Session:
    return dg.Session(mode="silent", async_=False, summary_on_exit=False)


def dataset(n: int = 64) -> TensorDataset:
    g = torch.Generator().manual_seed(0)
    return TensorDataset(torch.randn(n, 3, 8, 8, generator=g), torch.arange(n) % 10)


def test_attribute_passthrough() -> None:
    loader = DataLoader(dataset(), batch_size=16)
    watched = dg.watch(loader, session=silent())
    assert watched.dataset is loader.dataset
    assert watched.sampler is loader.sampler
    assert watched.batch_size == 16 and len(watched) == 4
    assert "role='train'" in repr(watched)
    with pytest.raises(AttributeError):
        _ = watched.not_an_attribute


def test_distributed_sampler_set_epoch_order() -> None:
    ds = dataset()
    ref = DataLoader(ds, batch_size=8, sampler=DistributedSampler(ds, 2, 0, shuffle=True))
    loader = DataLoader(ds, batch_size=8, sampler=DistributedSampler(ds, 2, 0, shuffle=True))
    watched = dg.watch(loader, session=silent())
    for epoch in range(2):
        ref.sampler.set_epoch(epoch)
        watched.sampler.set_epoch(epoch)
        for a, b in zip(ref, watched, strict=True):
            assert torch.equal(a[1], b[1])


def test_workers_and_pin_memory() -> None:
    loader = DataLoader(
        # spawn: forking after TensorFlow/JAX started threads in this process is unsafe.
        dataset(),
        batch_size=16,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
    )
    sess = silent()
    watched = dg.watch(loader, session=sess)
    labels = torch.cat([y for _, y in watched])
    assert torch.equal(labels, torch.arange(64) % 10)
    pinned = dg.watch(DataLoader(dataset(), batch_size=16, pin_memory=True), session=sess)
    assert sum(1 for _ in pinned) == 4


def test_iterable_dataset_loader() -> None:
    class Stream(IterableDataset):
        def __iter__(self):  # type: ignore[no-untyped-def]
            for i in range(20):
                yield torch.full((4,), float(i)), i % 3

    watched = dg.watch(DataLoader(Stream(), batch_size=5), session=silent())
    with pytest.raises(TypeError):
        len(watched)
    assert [int(y[0]) for _, y in watched] == [0, 2, 1, 0]


def test_ddp_non_zero_rank_does_not_report(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 2)
    sess = silent()
    batches = [(torch.zeros(0, 3), torch.zeros(0))]
    watched = dg.watch(DataLoader(batches, batch_size=None), session=sess)
    list(watched)
    assert not sess.reporter.enabled
    assert ("empty_batch", "empty_batch") in codes(sess)  # still inspected on every rank


def test_adapter_transfers_only_subsample_and_upcasts() -> None:
    batch = (torch.randn(200, 4).to(torch.bfloat16), torch.arange(200, dtype=torch.int64))
    chosen = np.array([0, 5, 199])
    out = adapt(batch, lambda n: chosen)
    (p0, x), (p1, y) = out.leaves
    assert (p0, p1) == ("0", "1") and out.batch_size == 200
    assert x.dtype == np.float32 and x.shape == (3, 4)
    assert y.tolist() == [0, 5, 199]
    sparse = adapt((torch.eye(3).to_sparse(),), lambda n: np.arange(n))
    assert sparse.notes and sparse.leaves == []


def test_end_to_end_training() -> None:
    torch.manual_seed(0)
    x = torch.randn(320, 20)
    y = (x[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    sess = dg.Session(mode="warn", summary_on_exit=False)
    watched = dg.watch(loader, session=sess, num_classes=2)
    model = torch.nn.Sequential(torch.nn.Linear(20, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    steps, first, last = 0, None, None
    for xb, yb in watched:
        loss = torch.nn.functional.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
        last = loss.item()
        steps += 1
    sess.flush()
    assert steps == 20 and last < first
    # Every batch is either inspected or skipped (never waited for); how many are skipped
    # depends on machine speed.
    stats = sess.stats()
    assert stats["inspected"] + stats["skipped"] == 20 and stats["inspected"] > 0
    assert [f for f in sess.findings if f.rank >= 1] == []
    sess.close()
