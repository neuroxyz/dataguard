# `label_learnability`: Labels are learnable from inputs

## What it detects

| code | severity | when |
|---|---|---|
| `labels_unlearnable` | warning, confidence 0.2-0.6 | a linear probe does no better than on shuffled labels after >= 2,000 items |

## Why it hurts

If labels were permuted once relative to the inputs (a sorted file list paired with an unsorted label list, an off-by-one in an index), every epoch shows the same wrong pairs, so label_consistency cannot see it. DataGuard periodically fits a cheap linear probe on small features of the inspected training items and compares its held-out accuracy with the same probe trained on shuffled labels. Labels that are no more predictable than shuffled ones point to a misalignment. Hard tasks can also look unlearnable to a linear probe, so this is a hint to inspect, not proof.

## Example finding

```text
DataGuard [warning] label_learnability: Labels look unlearnable from the inputs (train, step 31, leaf '1')
  A simple probe predicts these labels from the inputs no better than from shuffled labels (22.7% vs 23.1%; majority class 27.0%), which happens when inputs and labels are misaligned. Hard tasks can also look unlearnable to a linear probe, so treat this as a hint to inspect a few labeled examples, not as proof.
  evidence: items=2048, probe_accuracy=0.226562, margin=0.03, permuted_label_accuracy=0.231445, majority_chance=0.269531, classes=5
  fix (torch): x, y = next(iter(loader)); show_grid(x[:16], titles=y[:16])  # do labels match?
    # check that inputs and labels come from the same index / the same file order
```

## Fixes

=== "PyTorch"

    ```python
    x, y = next(iter(loader)); show_grid(x[:16], titles=y[:16])  # do labels match?
    # check that inputs and labels come from the same index / the same file order
    ```

=== "TensorFlow"

    ```python
    for x, y in ds.take(1): show_grid(x[:16], titles=y[:16])  # do labels match?
    # check zip() order and that both sides use the same shuffle seed
    ```

=== "JAX"

    ```python
    # Plot a few inputs with their labels and check the indexing that pairs them.
    ```

## Configuration

Set options per check with `dg.configure(checks={"label_learnability": {...}})` or
`dg.Session(checks={"label_learnability": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `every_batches` | `25` |
| `min_items` | `2000` |
| `buffer_items` | `4000` |
| `margin` | `0.03` |
| `ridge_lambda` | `10.0` |
| `max_classes` | `200` |
| `permutations` | `2` |

Disable the check with `dg.configure(disable=["label_learnability"])`.

## Known false positives

Hard tasks can look unlearnable to a linear probe on 8x8 thumbnails or bag-of-tokens features; treat the warning as a hint.
