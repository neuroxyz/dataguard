# `val_augmentation`: Random augmentation on validation data

## What it detects

| code | severity | when |
|---|---|---|
| `random_val_transform` | warning | validation items that come back altered in a later pass (flip or crop) |

## Why it hurts

Validation must see the same inputs every time, otherwise scores fluctuate between evaluations for reasons unrelated to the model, early stopping and checkpoint selection pick noise, and results are not reproducible. The usual cause is reusing the training transform (RandomCrop, RandomHorizontalFlip, tf.image.random_*) for the validation set. DataGuard needs at least two validation passes to tell.

## Example finding

```text
DataGuard [warning] val_augmentation: Random augmentation appears to be applied to validation data (val, step 3, leaf '0')
  48% of val images that reappeared in a later pass came back altered (random flip). Random augmentation appears to be applied to validation data, so scores change between evaluations for reasons that have nothing to do with the model, and model selection picks noise.
  evidence: split=val, items_changed=46, items_stable=50, changed_fraction=0.479167, flip_share=0.978261, passes=2, likely_transform=random flip
  fix (torch): val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(), normalize])  # no Random* here
```

## Fixes

=== "PyTorch"

    ```python
    val_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(), normalize])  # no Random* here
    ```

=== "TensorFlow"

    ```python
    val_ds = val_ds.map(preprocess_eval)  # no tf.image.random_* in the eval pipeline
    ```

=== "JAX"

    ```python
    # Apply random flips/crops only when train=True; eval must be deterministic.
    ```

## Configuration

Set options per check with `dg.configure(checks={"val_augmentation": {...}})` or
`dg.Session(checks={"val_augmentation": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `min_changed` | `3` |
| `min_changed_fraction` | `0.05` |
| `flip_tolerance` | `0.35` |
| `crop_tolerance` | `0.8` |
| `near_distance` | `0` |
| `flip_distance` | `4` |

Disable the check with `dg.configure(disable=["val_augmentation"])`.

## Known false positives

Validation pipelines that are random on purpose (test-time augmentation) are reported; disable the check for them. Detection needs the same validation batches inspected in two passes; in very fast loops the asynchronous queue may skip them, so a random flip can go unnoticed. Use `dg.Session(async_=False)` for an audit. See [Known limitations](../limitations.md).
