# Known limitations

Every miss and every false positive measured by the benchmark is listed here with the
reason it happens, together with problems found while building the examples. Nothing has
been tuned away: the thresholds that produced these results are the defaults that ship.
Proposed threshold changes are at the end; they have **not** been applied.

## From the quick benchmark (`results/results.md`, 1 seed, CPU)

Detection: 32 of 33 applicable bug/dataset combinations are detected in each framework. False
positives: 4 of 11 clean runs in PyTorch, 2 of 11 in TensorFlow and 4 of 11 in JAX raised at
least one warning, all on CIFAR-10.

### Miss: `train_val_overlap_near` on tabular data (all frameworks)

Tabular rows are fingerprinted by their exact bytes only, as specified, so a validation row
copied from training with 1% noise is a different row to DataGuard. Exact copies of tabular
rows are detected. A quantized row fingerprint would catch noisy copies; it is not
implemented yet.

### False positive: `split_overlap` / `near_duplicate` on clean CIFAR-10 (all frameworks)

This is the dominant false positive. It appears on the clean baseline and on every quirk
variant, and also as an extra warning on most buggy vision runs (see "Other warnings" in
the results). The CIFAR-10 test set genuinely contains images very similar to training
images, and at the default settings (8x8 average-hash distance <= 4, thumbnail difference
<= 0.35, reporting above 2%) the measured natural near-duplicate rate between our 3,000-image
train subset and 600-image validation subset is 2.0% to 6.5% depending on the run, right on
or above the reporting line.

### False positive: `val_augmentation` without validation augmentation (occasional)

Seen in some vision runs (PyTorch clean-with-augmentation quirk; extra warnings on a few
buggy runs). With asynchronous inspection some validation batches are inspected in one pass
but not the other. Items without a positional counterpart are then searched among all
earlier validation images by hash, and look-alike CIFAR images that pass the crop tolerance
(thumbnail difference <= 0.8) are counted as "changed". Positional comparisons alone do not
cause this.

### False positive: `split_drift` / `normalization_differs` (rare, TensorFlow)

Seen on `train_not_shuffled` runs (tabular and vision) in TensorFlow. With training data
sorted by label, the first epoch's statistics and the per-class composition of inspected
batches differ from validation; testing every feature after every validation batch at 3
standard errors then lets one feature cross the line. Raising the threshold to 5 removes it
but also hides the BGR finding below, so it is kept at 3.

### Weakness: `val_bgr` is found as a normalization difference, not as a channel swap

On normalized CIFAR-10 the injected BGR validation set is reported by `split_drift` as
`normalization_differs` (a warning) in every framework, but the stronger `channel_order`
error does not fire: with 600 validation items, the cross-channel correlation test is not
decisive enough. The bug is caught, with a less specific message.

### Overhead

Measured on CPU only (no GPU was available), median of 3 epochs of 3,000 CIFAR images:
PyTorch +5.3%, TensorFlow custom loop +42.4%, TensorFlow Keras `fit` +30.2%, JAX -14.7%.
The negative JAX number is measurement noise (only 3 repeats on a shared CPU), not a
speed-up; treat JAX as "within noise" until a `--full` run with 5 repeats. The TensorFlow
overhead is the largest measured. It has not been profiled yet; the likely cause is that the
inspected items of every one of the first 50 batches are gathered and converted to numpy on
the training thread, which is significant next to TensorFlow's fast compiled step on small
images. Keras mode additionally routes batches through a Python generator.

## Proposed threshold changes (not applied)

Two candidate sets were evaluated with config overrides, without changing the defaults, on
the vision cases that showed problems (`benchmarks/results` for the defaults).

**Candidate A**: `split_overlap`: `phash_distance=2`, `thumbnail_tolerance=0.2`,
`near_min_rate=0.05`; `val_augmentation`: `crop_tolerance=0.6`, `min_changed_fraction=0.1`;
`split_drift`: `z_threshold=5`. PyTorch, seed 0: removes the `near_duplicate` false positives
and still detects the injected near overlap (17% estimated), but **misses `val_random_crop`
and `val_bgr`**, and still reports `val_augmentation` on the train-augmentation quirk.
Not recommended.

**Candidate B (recommended)**: `split_overlap`: `phash_distance=2`, `thumbnail_tolerance=0.2`,
`near_min_rate=0.05`; `val_augmentation`: `near_distance=0` (search unpositioned items only
by identical hash, not by near hash); `split_drift` unchanged. PyTorch, TensorFlow and JAX,
seeds 0 and 1, ten vision cases each (clean, three quirks, exact and near overlap, random
crop, random flip, BGR, unscaled pixels): **no false positives**, every bug detected except
`val_random_flip` in PyTorch (missed on both seeds; detected in TensorFlow and JAX).

Candidate B removes every false positive seen in the quick benchmark at the cost of the
PyTorch random-flip case, whose detection then depends on the same validation batches being
inspected in both passes. Applying it is a decision for the maintainer; after approval the
defaults change in `split_overlap.py` and `val_augmentation.py` and the benchmark is rerun.

## Found outside the benchmark

### Near-duplicate false positives on low-detail images (MNIST)

On clean MNIST (12,000 train / 2,000 test digits, matching preprocessing), `split_overlap`
reports `near_duplicate` for about 90% of inspected test digits. The near-duplicate test
compares 8x8 average hashes (Hamming distance <= 4) and confirms with a contrast-normalized
8x8 thumbnail (mean absolute difference <= 0.35). Handwritten digits on a black background
have so little detail at 8x8 that, with thousands of training digits to compare against,
almost every test digit has a training look-alike that passes both tests. Natural-image
datasets have far more texture at 8x8 and do not show this; see the clean CIFAR-10 rows of
the results.

Workaround until a fix ships: `dg.configure(checks={"split_overlap": {"phash_distance": 0}})`
keeps exact-overlap detection and reduces near-duplicate matching to identical hashes.

### Asynchronous inspection skips batches in tight loops

The background queue holds 4 batches. A loop with almost no work per batch (iterating a
loader without training, or a very fast validation pass) fills it and the remaining batches
are skipped rather than waited for. Checks that compare validation passes then see fewer
items. Real training steps leave enough time; for audits without training use
`dg.Session(async_=False)`.

### Exact fingerprints cannot follow augmented inputs

`label_consistency` recognizes an input when it comes back byte-identical in a later epoch.
With random training augmentation inputs never repeat, so labels shuffled per epoch go
unnoticed by this check. `label_learnability` still reports them when the labels are
unlearnable as a result.

### Tabular near-duplicates

Tabular rows are fingerprinted by exact bytes only, so validation rows copied from training
with added noise are not recognized (`train_val_overlap_near` on tabular data).
