# DataGuard benchmark

A reproducible bug-injection benchmark: it injects known data-pipeline bugs into real
training runs in PyTorch, TensorFlow and JAX, and measures whether DataGuard reports them,
how early, how often it raises false alarms on clean pipelines, and what it costs in
training time.

## Reproduce

```bash
pip install -e ".[all,dev]" flax optax tokenizers matplotlib
python -m benchmarks.run --quick   # 1 seed, 3k-item subsets: about 10-15 minutes on a laptop CPU
python -m benchmarks.run --full    # 3 seeds, 10k/20k-item subsets: about 1-2 hours on CPU
```

The full run trains a few hundred small models in one process with all three frameworks
loaded; on a 16 GB machine with other programs open it was once stopped for low memory, so
close memory-hungry programs first. Results are saved after every run
(`"complete": false` until the end), so an interrupted run keeps what it measured; the
markdown table and chart are written at the end, or with `python -m benchmarks.report`.

Results are written to `benchmarks/results/`:

- `results.json`: every run (framework, dataset, bug, seed, findings, first detection
  step, final loss, timing) and the overhead measurements.
- `results.md`: the generated tables.
- `overhead.png`: overhead per framework.

Re-render the tables and chart from an existing `results.json` with
`python -m benchmarks.report benchmarks/results/results.json`.

Useful flags: `--frameworks torch,jax`, `--datasets text`, `--bugs val_bgr,val_random_flip`,
`--skip-overhead`, `--out DIR`.

## Datasets

Downloaded once and cached in `benchmarks/.cache/` (git-ignored):

| kind | source | train / val (full) | train / val (quick) |
|---|---|---|---|
| vision | CIFAR-10 (32x32 RGB, 10 classes) | 10,000 / 2,000 | 3,000 / 600 |
| text | AG News, `bert-base-uncased` tokenizer (`tokenizers` library), max length 128 | 20,000 / 2,000 | 3,000 / 600 |
| tabular | synthetic, numpy: 20 features on mixed scales, 5 classes | 10,000 / 2,000 | 3,000 / 600 |

If a download fails, a synthetic dataset of the same shapes is used and the results say so
in the "Datasets" line, so real and synthetic results are never mixed silently.

## What is injected

`bugs.py` defines each bug as a function from a clean `PipelineConfig` to a buggy one. The
same config builds the PyTorch `DataLoader`, the `tf.data.Dataset` and the JAX iterable, so
a bug is identical across frameworks. Every bug names the check expected to report it:

| bug | what changes | expected check |
|---|---|---|
| labels_shuffled_per_epoch | train labels re-permuted every epoch | `label_consistency` |
| labels_permuted_once | train labels permuted once | `label_learnability` |
| train_val_overlap_exact | 10% of val items copied from train | `split_overlap` |
| train_val_overlap_near | the same with light noise / one token changed | `split_overlap` |
| val_random_flip | random horizontal flip on val | `val_augmentation` |
| val_random_crop | random pad-and-crop on val | `val_augmentation` |
| pixels_unscaled | float pixels left in [0, 255] | `normalization` |
| val_unnormalized | val skips normalization | `split_drift` |
| double_normalization | Normalize applied twice | `normalization` |
| val_bgr | val loaded as BGR | `split_drift` |
| nchw_nhwc_swap | a wrong permute gives (B, H, C, W) | `channel_layout` |
| train_not_shuffled | train sorted by label, no shuffling | `labels` |
| label_out_of_range | 2% of labels equal `num_classes` | `labels` |
| wrong_vocab_size | model vocabulary 20,000 < tokenizer's 30,522 | `tokenizer` |
| pad_id_mismatch | padded with `[SEP]` while the model's pad id is 0 | `tokenizer` |
| mask_inverted | attention mask inverted | `padding_mask` |
| mask_all_ones | attention mask all ones | `padding_mask` |
| mixed_padding_side | half the rows left-padded | `padding_mask` |
| nan_injection | 0.5% of train items contain a NaN | `nonfinite` |

Clean variants measure false positives: the clean baseline plus three pipelines with
legitimate quirks: train-only augmentation, strong class imbalance, and mixup with
`soft_labels=True`.

## How runs are scored

- Each run trains a small model for 2 epochs on CPU: a ResNet-8-style CNN (vision), one
  transformer encoder layer (text) or an MLP (tabular), with a validation pass after every
  epoch. DataGuard runs with default settings (`mode="silent"` so the log stays readable,
  asynchronous inspection, default sampling).
- **Detected** means the expected check reported a finding with severity warning or error.
  The first detection step is the watcher step of the first such finding.
- **False positive** means any warning or error on a clean variant.
- Labels are clamped into range and token ids into the vocabulary inside the training step,
  the way such values silently wrap or clamp on many accelerators. This keeps buggy runs
  training (as they would on a GPU) instead of crashing on CPU.
- **Overhead** is the median wall-clock time of one training epoch (after a warm-up epoch),
  with and without DataGuard, over 3 (quick) or 5 (full) repeats, for each framework and for
  TensorFlow in both custom-loop and Keras `fit` modes. Keras mode routes batches through
  `tf.data.Dataset.from_generator`, which costs some of tf.data's pipelining; that cost is
  included. When a GPU is available its device is shown; otherwise all numbers are CPU.

## Results

See [results/results.md](results/results.md) and
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for misses and false positives and why they
happen.
