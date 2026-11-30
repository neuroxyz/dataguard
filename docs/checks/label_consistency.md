# `label_consistency`: Inputs and labels stay paired

## What it detects

| code | severity | when |
|---|---|---|
| `label_changed` | error | the same input with a different label in a later epoch |

## Why it hurts

When inputs and labels are shuffled separately (two shuffled datasets zipped, a label array permuted on its own, an index bug in __getitem__), every epoch pairs inputs with different labels. The model can only learn the label frequencies, and the loss plateaus without any error. DataGuard detects this when the same input comes back in a later epoch with a different label. Inputs that change every epoch (random augmentation) cannot be tracked this way; label_learnability covers that.

## Example finding

```text
DataGuard [error] label_consistency: Inputs and labels are misaligned (train, step 6, leaf '1')
  86% of train inputs seen again in a later epoch came with a different label: inputs and labels are misaligned (labels shuffled separately from inputs?). The model cannot learn a mapping that changes every epoch. If labels are legitimately soft (mixup/cutmix), pass soft_labels=True.
  evidence: split=train, repeated_inputs=192, label_changed=165, change_rate=0.859375
  fix (torch): # Keep inputs and labels in one Dataset and index both with the same i:
    def __getitem__(self, i): return self.x[i], self.y[i]  # never shuffle y separately
```

## Fixes

=== "PyTorch"

    ```python
    # Keep inputs and labels in one Dataset and index both with the same i:
    def __getitem__(self, i): return self.x[i], self.y[i]  # never shuffle y separately
    ```

=== "TensorFlow"

    ```python
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(n)  # shuffle pairs together
    # not: zip(x_ds.shuffle(n), y_ds.shuffle(n))
    ```

=== "JAX"

    ```python
    perm = rng.permutation(n); x, y = x[perm], y[perm]  # one permutation for both
    ```

## Configuration

Set options per check with `dg.configure(checks={"label_consistency": {...}})` or
`dg.Session(checks={"label_consistency": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `min_conflicts` | `3` |
| `min_conflict_rate` | `0.2` |
| `soft_labels` | `False` |

Disable the check with `dg.configure(disable=["label_consistency"])`.

## Known false positives

Datasets with duplicate inputs carrying different labels (label noise) produce a few conflicts; the 20% conflict-rate threshold keeps them quiet. Mixup/cutmix need `soft_labels=True`.
