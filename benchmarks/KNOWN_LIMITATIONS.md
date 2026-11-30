# Known limitations

Every miss and every false positive measured by the benchmark is listed here with the
reason it happens, together with problems found while building the examples. Nothing is
hidden: the thresholds that produced these results are the defaults that ship.

## From the quick benchmark (`results/results.md`, 1 seed, CPU)

Detection: 32 of 33 applicable bug/dataset combinations in PyTorch and JAX, 31 of 33 in
TensorFlow. False positives: 0 of 11 clean runs in every framework.

### Miss: `train_val_overlap_near` on tabular data (all frameworks)

Tabular rows are fingerprinted by their exact bytes only, so a validation row copied from
training with 1% noise is a different row to DataGuard. Exact copies of tabular rows are
detected. A quantized row fingerprint would catch noisy copies; it is not implemented yet.

### Miss: `labels_permuted_once` on vision in TensorFlow (quick mode)

`label_learnability` needs 2,000 inspected training items before it fits its probe. The
TensorFlow training step on 32x32 images is fast, so the asynchronous queue (4 batches)
fills and about 40% of batches are skipped rather than slowing training down. With the
quick benchmark's 3,000 training images and 2 epochs, the probe buffer stays below 2,000
items and the probe never runs. PyTorch skips about 10% of batches and detects it at step
31. The same check detected it in TensorFlow (step 70) in an earlier run with otherwise
identical settings, and in the vision part of a full run (10,000 training images) it was
detected on all 3 seeds. So this is a sample-size effect: larger datasets, more epochs,
`full_first`/`every` settings that inspect more batches, or `async_=False` all avoid it.

### Extra warnings on buggy runs

Besides the expected check, some buggy runs raise other, legitimate warnings (see "Other
warnings" in the results). `label_learnability` also fires on `labels_shuffled_per_epoch`,
which is correct: labels that change every epoch are unlearnable. `split_drift` reports
`normalization_differs` on TensorFlow runs whose training data is sorted by label; that bug
is real, but the warning describes a symptom (per-class statistics of the first inspected
batches differ from validation) rather than the cause, which the `labels` check reports.

### Overhead varies between runs

Overhead is measured as the median of 3 epochs in quick mode. Two quick runs on the same
machine gave TensorFlow custom-loop overheads of +42.4% and +3.4%, and JAX overheads of
-14.7% and +0.6%. With 3 repeats on a shared CPU these numbers are noisy; use the `--full`
run (5 repeats) for decisions. No GPU was available, so all numbers are CPU only.

## Partial full run

A `--full` run (3 seeds, 10,000 CIFAR-10 training images) was stopped after its vision part
(155 runs) because the machine ran low on memory; the text and tabular parts and the
overhead measurement did not run, and no result files were written. From its log: every
one of the 14 vision bugs was detected on all 3 seeds in PyTorch, TensorFlow and JAX, and
none of the 29 clean vision runs raised a false warning. The runner now saves results after
every run and releases framework state between runs; see the benchmark README for memory
needs.

## Found outside the benchmark

### Near-duplicate false positives on low-detail images (MNIST)

On clean MNIST (12,000 train / 2,000 test digits, same preprocessing), `split_overlap`
reports `near_duplicate` for about 36% of inspected test digits (about 90% with the
earlier, looser defaults). Handwritten digits on a black background have so little detail
at 8x8 that, among thousands of training digits, many test digits have a look-alike that
passes both the hash test and the thumbnail test. Natural-image datasets have more texture
at 8x8; clean CIFAR-10 runs no longer show this.

Workaround for such datasets, keeping exact-overlap detection:
`dg.configure(checks={"split_overlap": {"near_min_rate": 1.1}})`.

### Asynchronous inspection skips batches in fast loops

The background queue holds 4 batches. A loop with little work per batch (fast training
steps, iterating without training, a quick validation pass) fills it and further batches
are skipped rather than waited for. Checks that need many items (`label_learnability`) or
the same items in two validation passes (`val_augmentation`) then see less data. For
audits use `dg.Session(async_=False)`.

### Exact fingerprints cannot follow augmented inputs

`label_consistency` recognizes an input when it comes back byte-identical in a later epoch.
With random training augmentation inputs never repeat, so labels shuffled per epoch go
unnoticed by this check. `label_learnability` still reports them when the labels become
unlearnable.

### `val_bgr` is found as a normalization difference, not as a channel swap

On normalized CIFAR-10 an injected BGR validation set is reported by `split_drift` as
`normalization_differs` (a warning), but the more specific `channel_order` error does not
fire: with 600 validation items the cross-channel correlation test is not decisive. The
bug is caught, with a less specific message.

## Threshold history

Version 0.1.0 ships tightened near-duplicate defaults, chosen after the first benchmark run
showed false warnings on every clean CIFAR-10 run (natural near-duplicates between the
CIFAR-10 train and test sets measured at 2-6% of the validation subset):

| check | option | before | now |
|---|---|---|---|
| `split_overlap` | `phash_distance` | 4 | 2 |
| `split_overlap` | `thumbnail_tolerance` | 0.35 | 0.2 |
| `split_overlap` | `near_min_rate` | 0.02 | 0.05 |
| `val_augmentation` | `near_distance` | 6 | 0 |

Before the change the quick benchmark had 4, 2 and 4 clean runs with false warnings
(PyTorch, TensorFlow, JAX); after it, none. The injected 10% near-duplicate overlap is still
detected on vision and text data. One case is borderline: `val_random_flip` in PyTorch was
missed on two seeds in a targeted test with the new settings, but detected in the benchmark
rerun. Whether it is caught depends on the same validation batches being inspected in both
passes, which the asynchronous queue does not guarantee.
