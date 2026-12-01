# DataGuard

DataGuard catches silent data-pipeline bugs while your model trains, in PyTorch, TensorFlow and JAX.

<!-- demo.gif -->

Unscaled pixels, labels shuffled apart from their inputs, validation images that also sit in
the training set, a tokenizer that does not match the model: none of these crash. Training
runs, the loss moves, and the model is quietly worse. DataGuard wraps your existing loader,
inspects a sample of the real batches on a background thread, and tells you in plain English
what is wrong, why it hurts, and how to fix it in your framework.

```bash
pip install dataguard-ml            # numpy only; frameworks are optional
pip install "dataguard-ml[torch]"   # or [tf], [jax], [all]
```

The package installs as `dataguard-ml` and imports as `dataguard`.

## Quickstart

**PyTorch**

```python
import dataguard as dg

train_loader = dg.watch(
    DataLoader(train_ds, batch_size=64, shuffle=True), role="train", num_classes=10
)
val_loader = dg.watch(DataLoader(val_ds, batch_size=256), role="val", num_classes=10)
```

**TensorFlow / Keras**

```python
import dataguard as dg

model.fit(
    dg.watch(train_ds, keras=True, num_classes=10),
    validation_data=dg.watch(val_ds, role="val", keras=True, num_classes=10),
)
```

**JAX** (any iterable of pytrees: grain, `tf.data` `.as_numpy_iterator()`, generators)

```python
import dataguard as dg

for batch in dg.watch(train_batches, role="train", num_classes=10):
    state, loss = train_step(state, batch)
```

The wrapped loader yields the very same batches in the same order; `len()`, attributes,
`DistributedSampler.set_epoch` and multi-worker loading keep working. DataGuard never raises
in its default `warn` mode.

## What a finding looks like

Real output from `examples/torch_cifar.py` (validation reuses the random training transform)
and `examples/jax_flax_mnist.py` (pixels cast to float but not divided by 255):

```text
DataGuard [warning] val_augmentation: Random augmentation appears to be applied to validation data (val, step 8, leaf '0')
  47% of val images that reappeared in a later pass came back altered (random flip). Random augmentation appears to be applied to validation data, so scores change between evaluations for reasons that have nothing to do with the model, and model selection picks noise.
  evidence: split=val, items_changed=30, items_stable=34, changed_fraction=0.46875, flip_share=1.0, passes=2, likely_transform=random flip
  fix (torch): val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(), normalize])  # no Random* here

DataGuard [error] normalization: Pixels are not scaled (train, step 2, leaf 'image')
  Float image 'image' has values up to 255.0, i.e. raw [0, 255] pixels. Inputs about 100x larger than expected saturate activations and blow up early gradients, so the model trains much worse than it should without any error being raised.
  evidence: leaf=image, min=0.0, max=255.0, channel_mean=[34.7225], channel_std=[80.0609], batches=3
  fix (jax): x = jnp.asarray(x, jnp.float32) / 255.0
```

Findings are deduplicated (repeats increase a count), collected in `session.findings`, and
exported with `session.summary()`, `session.to_json()` or `session.to_html()` (one
self-contained file). Use `dg.explain("split_overlap")` for the long explanation of a check.

## Benchmark

Results of `python -m benchmarks.run --quick` (CIFAR-10, AG News and synthetic tabular
data; 3,000 training items, 2 epochs, 1 seed, CPU). Each cell counts datasets on which the
expected check reported the injected bug at warning or error level.

| bug | expected check | PyTorch | TensorFlow | JAX |
|---|---|---|---|---|
| double_normalization | `normalization` | 1/1 | 1/1 | 1/1 |
| label_out_of_range | `labels` | 3/3 | 3/3 | 3/3 |
| labels_permuted_once | `label_learnability` | 3/3 | 2/3 (missed: vision) | 3/3 |
| labels_shuffled_per_epoch | `label_consistency` | 3/3 | 3/3 | 3/3 |
| mask_all_ones | `padding_mask` | 1/1 | 1/1 | 1/1 |
| mask_inverted | `padding_mask` | 1/1 | 1/1 | 1/1 |
| mixed_padding_side | `padding_mask` | 1/1 | 1/1 | 1/1 |
| nan_injection | `nonfinite` | 2/2 | 2/2 | 2/2 |
| nchw_nhwc_swap | `channel_layout` | 1/1 | 1/1 | 1/1 |
| pad_id_mismatch | `tokenizer` | 1/1 | 1/1 | 1/1 |
| pixels_unscaled | `normalization` | 1/1 | 1/1 | 1/1 |
| train_not_shuffled | `labels` | 3/3 | 3/3 | 3/3 |
| train_val_overlap_exact | `split_overlap` | 3/3 | 3/3 | 3/3 |
| train_val_overlap_near | `split_overlap` | 2/3 (missed: tabular) | 2/3 (missed: tabular) | 2/3 (missed: tabular) |
| val_bgr | `split_drift` | 1/1 | 1/1 | 1/1 |
| val_random_crop | `val_augmentation` | 1/1 | 1/1 | 1/1 |
| val_random_flip | `val_augmentation` | 1/1 | 1/1 | 1/1 |
| val_unnormalized | `split_drift` | 2/2 | 2/2 | 2/2 |
| wrong_vocab_size | `tokenizer` | 1/1 | 1/1 | 1/1 |
| **clean runs with any false warning** | | 0/11 | 0/11 | 0/11 |
| **epoch-time overhead (CPU)** | | +7.2% | +3.4% loop, +11.4% Keras fit | +0.6% |

The two misses are explained in [KNOWN_LIMITATIONS](https://github.com/neuroxyz/dataguard/blob/main/benchmarks/KNOWN_LIMITATIONS.md): noisy
tabular copies are not fingerprinted, and in TensorFlow's fast training loop the
asynchronous queue skipped enough batches that the label probe never reached its 2,000
items. Overhead numbers come from 3 repeats on a shared CPU and vary between runs (see
KNOWN_LIMITATIONS). Full tables, first-detection steps and the overhead chart are in
[benchmarks/results](https://github.com/neuroxyz/dataguard/blob/main/benchmarks/results/results.md); reproduce them with
`python -m benchmarks.run --quick`.

## What it checks

| check | catches |
|---|---|
| [`nonfinite`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/nonfinite.md) | NaN or Inf in any float input |
| [`normalization`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/normalization.md) | unscaled [0, 255] pixels, scaled-but-not-normalized images, double normalization, constant inputs |
| [`channel_layout`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/channel_layout.md) | channel axis in the wrong place, NCHW/NHWC mismatch, BGR hint |
| [`labels`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/labels.md) | out-of-range labels, float class labels, broken one-hot rows, training data sorted by label, skewed batches |
| [`tokenizer`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/tokenizer.md) | token ids outside the vocabulary, many unknown tokens, wrong pad id, missing BOS |
| [`padding_mask`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/padding_mask.md) | masks that attend padding, inverted or all-ones masks, mixed padding sides, right padding for causal LMs |
| [`split_overlap`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/split_overlap.md) | exact and near-duplicate items shared by train and val/test, with an overlap-rate estimate |
| [`val_augmentation`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/val_augmentation.md) | random flips or crops applied to validation data |
| [`label_consistency`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/label_consistency.md) | inputs coming back with different labels (labels shuffled separately) |
| [`label_learnability`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/label_learnability.md) | labels no more predictable than shuffled ones (a one-time misalignment) |
| [`split_drift`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/split_drift.md) | validation preprocessed differently: normalization, value range, RGB vs BGR, token lengths, padding side, label sets |
| [`empty_batch`](https://github.com/neuroxyz/dataguard/blob/main/docs/checks/empty_batch.md) | batches with zero items |

Documentation: [frameworks](https://github.com/neuroxyz/dataguard/blob/main/docs/frameworks.md) (DDP, `tf.distribute`, multi-host JAX),
[configuration](https://github.com/neuroxyz/dataguard/blob/main/docs/configuration.md), [FAQ](https://github.com/neuroxyz/dataguard/blob/main/docs/faq.md).

## How it relates to other tools

Static analyzers and linters for ML code, and pre- or post-training sanity checks, examine
model code, configuration, or a model's behavior on a test set. DataGuard looks at something
different: the actual batches flowing into training, across epochs and splits. The
approaches complement each other; a static check can confirm that a normalization step
exists in the code, while DataGuard confirms that the data reaching the model is in fact
normalized, consistently for training and validation.

## Limitations

DataGuard inspects a sample of batches and items, so rare problems can be missed, and its
statistical checks need a few batches (some need two epochs or two validation passes) before
they report. Some checks are heuristics with known false positives, documented on each check
page. Measured misses and false positives from the benchmark are listed in
[benchmarks/KNOWN_LIMITATIONS.md](https://github.com/neuroxyz/dataguard/blob/main/benchmarks/KNOWN_LIMITATIONS.md).

## Contributing

See [CONTRIBUTING.md](https://github.com/neuroxyz/dataguard/blob/main/CONTRIBUTING.md). Run `ruff check .`, `mypy` and `pytest` before
sending changes.

## License

MIT. See [LICENSE](https://github.com/neuroxyz/dataguard/blob/main/LICENSE).
