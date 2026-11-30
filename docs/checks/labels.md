# `labels`: Labels

## What it detects

| code | severity | when |
|---|---|---|
| `label_out_of_range` | error | labels < 0 or >= num_classes (ignore_index excluded) |
| `float_class_labels` | info | float labels holding only whole numbers |
| `one_hot_rows` | warning | 0/1 label rows that do not sum to 1 |
| `unshuffled` | warning | training batches ordered by label for >= 5 inspected batches |
| `batch_imbalance` | info | batches dominated by a class that is rare overall |

## Why it hurts

Label bugs rarely crash. On GPUs an out-of-range class id can silently produce garbage loss values; integer-valued float labels change what some losses compute; one-hot rows that do not sum to 1 rescale the loss; and data sorted by class makes every batch push the model toward one class, so it oscillates instead of learning.

## Example finding

```text
DataGuard [warning] labels: Training data looks sorted by label (train, step 4, leaf '1')
  The last 10 inspected training batches are ordered by label (one class after another). Training data looks sorted by label; did you forget shuffle=True? Each stretch of batches pulls the model toward one class, so it keeps forgetting the others.
  evidence: leaf=1, consecutive_sorted_batches=10, classes_in_run=[0, 1, 2, 3, 4]
  fix (torch): DataLoader(ds, batch_size=bs, shuffle=True)  # or DistributedSampler(shuffle=True)
```

## Fixes

=== "PyTorch"

    ```python
    DataLoader(ds, batch_size=bs, shuffle=True)  # or DistributedSampler(shuffle=True)
    ```

=== "TensorFlow"

    ```python
    ds = ds.shuffle(buffer_size=len_or_10_000, reshuffle_each_iteration=True).batch(bs)
    ```

=== "JAX"

    ```python
    perm = np.random.default_rng(epoch).permutation(n)  # iterate batches in perm order
    ```

## Configuration

Set options per check with `dg.configure(checks={"labels": {...}})` or
`dg.Session(checks={"labels": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `ignore_index` | `-100` |
| `sorted_min_batches` | `5` |
| `single_class_logp` | `-13.815510557964274` |
| `imbalance_batch_fraction` | `0.9` |
| `imbalance_global_fraction` | `0.3` |
| `multi_label` | `False` |

Disable the check with `dg.configure(disable=["labels"])`.

## Known false positives

Multi-label targets look like broken one-hot rows unless you pass `multi_label=True`. Validation data sorted by label is fine and not reported.
