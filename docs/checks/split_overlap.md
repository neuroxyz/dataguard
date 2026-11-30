# `split_overlap`: Train/validation overlap

## What it detects

| code | severity | when |
|---|---|---|
| `exact_overlap` | error | identical items in train and val/test |
| `near_duplicate` | warning | images within 2 bits of average hash (confirmed by an 8x8 thumbnail) or token sequences with MinHash Jaccard >= 0.9; reported above 5% of checked items |

## Why it hurts

Items that appear in both training and validation make validation scores optimistic: the model is graded on examples it memorized. Exact copies come from splitting after augmentation or concatenating sources twice; near copies come from re-encoded images, crops, or the same text with different whitespace. Only a sample of items is inspected, so the overlap rate is reported as an estimate with a confidence interval.

## Example finding

```text
DataGuard [error] split_overlap: val items also appear in training (val, step 0, leaf '0')
  About 10% of val items also appear in training (16 exact matches among 160 inspected items; 95% interval 6%-16%). The model is scored on examples it trained on, so val metrics overstate how well it generalizes.
  evidence: split=val, matches=16, val_items_checked=160, estimated_rate=0.1, ci95_low=0.062494, ci95_high=0.156264, train_coverage=1.0
  fix (torch): train_idx, val_idx = train_test_split(unique_ids, test_size=0.1)  # split by id
    # deduplicate before splitting, and split by source (patient, user, video), not row
```

## Fixes

=== "PyTorch"

    ```python
    train_idx, val_idx = train_test_split(unique_ids, test_size=0.1)  # split by id
    # deduplicate before splitting, and split by source (patient, user, video), not row
    ```

=== "TensorFlow"

    ```python
    # Deduplicate before splitting and split by source id, e.g.
    ds_val = ds.filter(lambda x, y, sid: in_val_ids(sid))
    ```

=== "JAX"

    ```python
    # Deduplicate before splitting and split by source id, never by row index.
    ```

## Configuration

Set options per check with `dg.configure(checks={"split_overlap": {...}})` or
`dg.Session(checks={"split_overlap": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `min_matches` | `3` |
| `min_rate` | `0.01` |
| `near_min_rate` | `0.05` |
| `phash_distance` | `2` |
| `thumbnail_tolerance` | `0.2` |
| `minhash_threshold` | `0.9` |

Disable the check with `dg.configure(disable=["split_overlap"])`.

## Known false positives

Real datasets contain natural near-duplicates across splits; the defaults (hash distance <= 2, thumbnail difference <= 0.2, reporting above 5%) keep clean CIFAR-10 below the line. Low-detail images are different: on clean MNIST about 36% of test digits match a training digit, so `near_duplicate` is not meaningful there. Use `dg.configure(checks={"split_overlap": {"near_min_rate": 1.1}})` to keep only exact overlap. Tabular data is fingerprinted by exact row only, so noisy tabular copies are missed. See [Known limitations](../limitations.md).
