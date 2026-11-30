"""Compact fingerprints of items for duplicate and overlap detection across splits.

* :func:`exact_hash` identifies byte-identical items.
* :func:`image_phash` is a 64-bit average hash that survives light noise, resizing and
  compression, so near-duplicate images land within a few bits of each other.
* :func:`token_minhash` is a MinHash signature over token 3-grams whose agreement rate
  estimates the Jaccard similarity of two sequences.

The stores keep a bounded number of entries; once full they use reservoir replacement so the
retained entries stay a uniform sample of everything seen.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

_U64 = np.uint64
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def exact_hash(item: Any) -> int:
    """Return a 64-bit hash of an item's dtype, shape and bytes."""
    arr = np.ascontiguousarray(item)
    h = hashlib.blake2b(digest_size=8)
    h.update(arr.dtype.str.encode())
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(arr.tobytes())
    return int.from_bytes(h.digest(), "little")


def to_gray(item: np.ndarray[Any, Any], layout: str | None) -> np.ndarray[Any, Any]:
    """Collapse one image to a 2-D float array by averaging its channels.

    Args:
        item: A single image: ``(C, H, W)`` for NCHW, ``(H, W, C)`` for NHWC or ``(H, W)``.
        layout: Layout of the batch the item came from, or ``None`` for grayscale.
    """
    x = np.asarray(item, dtype=np.float32)
    if layout == "NCHW" and x.ndim == 3:
        return np.asarray(x.mean(axis=0))
    if layout == "NHWC" and x.ndim == 3:
        return np.asarray(x.mean(axis=2))
    if x.ndim == 3:
        return np.asarray(x.mean(axis=int(np.argmin(x.shape))))
    return x


def _area_resize(x: np.ndarray[Any, Any], size: int, axis: int) -> np.ndarray[Any, Any]:
    n = x.shape[axis]
    if n < size:
        x = np.repeat(x, -(-size // n), axis=axis)
        n = x.shape[axis]
    edges = np.linspace(0, n, size + 1).astype(np.int64)
    sums = np.add.reduceat(x, edges[:-1], axis=axis)
    counts = np.diff(edges).astype(np.float32)
    shape = [1] * x.ndim
    shape[axis] = size
    return np.asarray(sums / counts.reshape(shape))


def downsample(
    item: np.ndarray[Any, Any], layout: str | None, size: int = 8
) -> np.ndarray[Any, Any]:
    """Area-downsample one image to ``(channels, size, size)`` without any imaging library."""
    x = np.asarray(item, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    elif layout == "NHWC" or (layout is None and x.shape[-1] < x.shape[0]):
        x = np.moveaxis(x, -1, 0)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return _area_resize(_area_resize(x, size, 1), size, 2)


def image_phash(item: np.ndarray[Any, Any], layout: str | None = None, flip: bool = False) -> int:
    """Return the 64-bit average hash of one image.

    The image is converted to grayscale, area-downsampled to 8x8, and each bit records whether
    a cell is brighter than the mean.

    Args:
        item: A single image, see :func:`to_gray` for accepted shapes.
        layout: ``"NCHW"``, ``"NHWC"`` or ``None``.
        flip: Hash the horizontally flipped image instead.
    """
    gray = to_gray(item, layout)
    if flip:
        gray = gray[:, ::-1]
    gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)
    small = _area_resize(_area_resize(gray, 8, 0), 8, 1)
    bits = (small > small.mean()).reshape(-1)
    return int(np.packbits(bits, bitorder="little").view("<u8")[0])


def popcount(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Number of set bits of each element of a uint64 array."""
    arr = np.ascontiguousarray(x, dtype=_U64)
    if hasattr(np, "bitwise_count"):
        return np.asarray(np.bitwise_count(arr))
    as_bytes = arr.view(np.uint8).reshape((*arr.shape, 8))
    return np.asarray(_POPCOUNT8[as_bytes].sum(axis=-1))


def hamming(a: int, b: int) -> int:
    """Hamming distance between two 64-bit hashes."""
    return (int(a) ^ int(b)).bit_count()


def _splitmix64(z: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    z = z + _U64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB)
    return np.asarray(z ^ (z >> _U64(31)))


def _seeds(k: int, seed: int) -> np.ndarray[Any, Any]:
    return np.random.default_rng(seed).integers(0, 2**63, size=k, dtype=np.int64).astype(_U64)


def strip_pad(ids: np.ndarray[Any, Any], pad_id: int | None) -> np.ndarray[Any, Any]:
    """Return the token ids of one sequence without pad ids."""
    seq = np.asarray(ids).reshape(-1)
    return seq if pad_id is None else seq[seq != pad_id]


def token_minhash(
    ids: np.ndarray[Any, Any], k: int = 64, pad_id: int | None = None, seed: int = 0
) -> np.ndarray[Any, Any]:
    """Return a MinHash signature over the token 3-grams of one sequence.

    Sequences shorter than three tokens use their shorter n-grams. The fraction of equal
    positions between two signatures estimates the Jaccard similarity of their 3-gram sets.

    Args:
        ids: Token ids of one sequence.
        k: Signature length.
        pad_id: Pad id to drop before forming n-grams.
        seed: Seed of the hash family; signatures are comparable only with the same seed.

    Returns:
        A uint64 array of length ``k``.
    """
    seq = strip_pad(ids, pad_id).astype(np.int64).astype(_U64) + _U64(1)
    if seq.size == 0:
        return np.full(k, np.iinfo(np.uint64).max, dtype=_U64)
    n = min(3, seq.size)
    with np.errstate(over="ignore"):
        grams = seq[: seq.size - n + 1] * _U64(0x9E3779B97F4A7C15)
        if n > 1:
            grams = grams ^ (seq[1 : seq.size - n + 2] * _U64(0xC2B2AE3D27D4EB4F))
        if n > 2:
            grams = grams ^ (seq[2:] * _U64(0x165667B19E3779F9))
        grams = np.unique(grams)
        hashed = _splitmix64(grams[None, :] ^ _seeds(k, seed)[:, None])
    return np.asarray(hashed.min(axis=1))


def minhash_similarity(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """Estimated Jaccard similarity of two MinHash signatures."""
    return float(np.mean(np.asarray(a) == np.asarray(b)))


@dataclass(frozen=True)
class Record:
    """Where a fingerprint was seen.

    Attributes:
        split: Split of the watcher.
        step: Watcher step of the batch.
        index: Position of the item in its batch.
        epoch: Epoch or evaluation pass.
        value: Optional payload, e.g. a label hash or an exact hash.
    """

    split: str
    step: int
    index: int
    epoch: int = 0
    value: int = 0


class _Slots:
    """Fixed-capacity columnar record storage with reservoir slot selection."""

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.size = 0
        self.seen = 0
        self.rng = np.random.default_rng(seed)
        self.split = np.zeros(self.capacity, dtype=np.int8)
        self.step = np.zeros(self.capacity, dtype=np.int64)
        self.index = np.zeros(self.capacity, dtype=np.int32)
        self.epoch = np.zeros(self.capacity, dtype=np.int32)
        self.value = np.zeros(self.capacity, dtype=np.int64)
        self.split_names: list[str] = []

    def next_slot(self) -> int | None:
        """Return the slot for a new entry, or ``None`` when the reservoir rejects it."""
        self.seen += 1
        if self.size < self.capacity:
            self.size += 1
            return self.size - 1
        j = int(self.rng.integers(0, self.seen))
        return j if j < self.capacity else None

    def write(self, slot: int, split: str, step: int, index: int, epoch: int, value: int) -> None:
        if split not in self.split_names:
            self.split_names.append(split)
        self.split[slot] = self.split_names.index(split)
        self.step[slot] = step
        self.index[slot] = index
        self.epoch[slot] = epoch
        # Payloads are 64-bit hashes; keep them in signed storage without overflow.
        self.value[slot] = np.int64(np.uint64(value & 0xFFFFFFFFFFFFFFFF).view(np.int64))

    def read(self, slot: int) -> Record:
        value = int(np.int64(self.value[slot]).view(np.uint64))
        return Record(
            self.split_names[int(self.split[slot])],
            int(self.step[slot]),
            int(self.index[slot]),
            int(self.epoch[slot]),
            value,
        )

    def nbytes(self) -> int:
        return int(
            sum(a.nbytes for a in (self.split, self.step, self.index, self.epoch, self.value))
        )


class FingerprintStore:
    """Bounded map from a 64-bit fingerprint to where it was first seen.

    Args:
        max_entries: Capacity; beyond it, reservoir replacement keeps a uniform sample.
        seed: Seed for the reservoir.
    """

    def __init__(self, max_entries: int = 200_000, seed: int = 0) -> None:
        self._slots = _Slots(max_entries, seed)
        self._keys = np.zeros(self._slots.capacity, dtype=_U64)
        self._where: dict[int, int] = {}

    def add(
        self, key: int, split: str, step: int, index: int = -1, epoch: int = 0, value: int = 0
    ) -> Record | None:
        """Insert ``key`` unless already present.

        Returns:
            The existing record if the key was already stored (which is left unchanged),
            otherwise ``None``.
        """
        slot = self._where.get(key)
        if slot is not None:
            return self._slots.read(slot)
        new = self._slots.next_slot()
        if new is None:
            return None
        old_key = int(self._keys[new])
        if self._where.get(old_key) == new:
            del self._where[old_key]
        self._keys[new] = _U64(key)
        self._where[key] = new
        self._slots.write(new, split, step, index, epoch, value)
        return None

    def lookup(self, key: int) -> Record | None:
        """Return the record stored for ``key``, if any."""
        slot = self._where.get(key)
        return None if slot is None else self._slots.read(slot)

    def __contains__(self, key: object) -> bool:
        return key in self._where

    def __len__(self) -> int:
        return len(self._where)

    @property
    def seen(self) -> int:
        """Number of distinct insert attempts, including ones the reservoir dropped."""
        return self._slots.seen

    @property
    def capacity(self) -> int:
        """Maximum number of entries."""
        return self._slots.capacity

    def nbytes(self) -> int:
        """Approximate memory use in bytes."""
        # A dict entry with two small ints costs about 100 bytes in CPython.
        return self._slots.nbytes() + self._keys.nbytes + 100 * len(self._where)


def thumbnail(item: np.ndarray[Any, Any], layout: str | None = None) -> np.ndarray[Any, Any]:
    """Return a contrast-normalized 8x8 grayscale thumbnail used to confirm near duplicates."""
    gray = np.nan_to_num(to_gray(item, layout), nan=0.0, posinf=0.0, neginf=0.0)
    small = _area_resize(_area_resize(gray, 8, 0), 8, 1).reshape(-1)
    return np.asarray(((small - small.mean()) / (small.std() + 1e-6)).astype(np.float16))


class PhashIndex:
    """Bounded set of image hashes searchable by Hamming distance.

    Args:
        capacity: Maximum number of hashes; reservoir replacement beyond it.
        seed: Seed for the reservoir.
        thumbnails: Also keep an 8x8 thumbnail per entry (128 bytes) for verification.
    """

    def __init__(self, capacity: int = 50_000, seed: int = 0, thumbnails: bool = False) -> None:
        self._slots = _Slots(capacity, seed)
        self._hashes = np.zeros(self._slots.capacity, dtype=_U64)
        self._thumbs = np.zeros((self._slots.capacity, 64), np.float16) if thumbnails else None

    def add(
        self,
        phash: int,
        split: str,
        step: int,
        index: int = -1,
        epoch: int = 0,
        value: int = 0,
        thumb: np.ndarray[Any, Any] | None = None,
    ) -> None:
        """Insert one hash with its record (and thumbnail, if the index keeps them)."""
        slot = self._slots.next_slot()
        if slot is None:
            return
        self._hashes[slot] = _U64(phash)
        if self._thumbs is not None and thumb is not None:
            self._thumbs[slot] = thumb
        self._slots.write(slot, split, step, index, epoch, value)

    def query_slots(self, phash: int, max_distance: int = 4) -> list[tuple[int, int]]:
        """Return ``(distance, slot)`` pairs within ``max_distance``, nearest first."""
        n = self._slots.size
        if n == 0:
            return []
        dist = popcount(self._hashes[:n] ^ _U64(phash))
        hits = np.flatnonzero(dist <= max_distance)
        order = hits[np.argsort(dist[hits], kind="stable")]
        return [(int(dist[i]), int(i)) for i in order]

    def query(self, phash: int, max_distance: int = 4) -> list[tuple[int, Record]]:
        """Return ``(distance, record)`` pairs within ``max_distance``, nearest first."""
        return [(d, self._slots.read(s)) for d, s in self.query_slots(phash, max_distance)]

    def record(self, slot: int) -> Record:
        """Return the record stored in ``slot``."""
        return self._slots.read(slot)

    def thumbnail(self, slot: int) -> np.ndarray[Any, Any] | None:
        """Return the thumbnail stored in ``slot``, if thumbnails are kept."""
        return None if self._thumbs is None else self._thumbs[slot]

    def __len__(self) -> int:
        return self._slots.size

    def nbytes(self) -> int:
        """Approximate memory use in bytes."""
        thumbs = 0 if self._thumbs is None else self._thumbs.nbytes
        return self._slots.nbytes() + self._hashes.nbytes + thumbs


class MinHashIndex:
    """Bounded set of MinHash signatures with LSH banding for near-duplicate lookup.

    With 8 bands of 8 rows a pair with Jaccard 0.9 becomes a candidate with probability
    above 0.98, while a pair at 0.5 does so only about 3% of the time.
    """

    def __init__(self, capacity: int = 20_000, k: int = 64, bands: int = 8, seed: int = 0):
        if k % bands:
            raise ValueError("k must be divisible by bands")
        self.k, self.bands = k, bands
        self._slots = _Slots(capacity, seed)
        self._sigs = np.zeros((self._slots.capacity, k), dtype=_U64)
        self._buckets: dict[int, int] = {}

    def _band_keys(self, sig: np.ndarray[Any, Any]) -> list[int]:
        rows = self.k // self.bands
        return [
            exact_hash(np.concatenate(([b], sig[b * rows : (b + 1) * rows])).astype(_U64))
            for b in range(self.bands)
        ]

    def add(
        self,
        sig: np.ndarray[Any, Any],
        split: str,
        step: int,
        index: int = -1,
        epoch: int = 0,
        value: int = 0,
    ) -> None:
        """Insert one signature with its record."""
        slot = self._slots.next_slot()
        if slot is None:
            return
        if self._slots.seen > self._slots.capacity:
            for key in self._band_keys(self._sigs[slot]):
                if self._buckets.get(key) == slot:
                    del self._buckets[key]
        self._sigs[slot] = sig
        for key in self._band_keys(sig):
            self._buckets[key] = slot
        self._slots.write(slot, split, step, index, epoch, value)

    def query(
        self, sig: np.ndarray[Any, Any], threshold: float = 0.9
    ) -> tuple[float, Record] | None:
        """Return the most similar stored signature at or above ``threshold``, if any."""
        best: tuple[float, Record] | None = None
        for slot in {self._buckets[k] for k in self._band_keys(sig) if k in self._buckets}:
            sim = minhash_similarity(self._sigs[slot], sig)
            if sim >= threshold and (best is None or sim > best[0]):
                best = (sim, self._slots.read(slot))
        return best

    def __len__(self) -> int:
        return self._slots.size

    def nbytes(self) -> int:
        """Approximate memory use in bytes."""
        return self._slots.nbytes() + self._sigs.nbytes + 100 * len(self._buckets)
