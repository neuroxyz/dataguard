# `empty_batch`: Empty batch

## What it detects

| code | severity | when |
|---|---|---|
| `empty_batch` | warning | a batch whose leading dimension is 0 |

## Why it hurts

A batch with zero items usually comes from a filter that removes everything, a sampler with no indices, or a final partial batch of size zero. The training step still runs, so the loss can become NaN (mean over zero items) or the step is silently wasted.

## Example finding

```text
DataGuard [warning] empty_batch: Empty batch (train, step 0)
  The loader yielded a batch with zero items. Training on an empty batch wastes a step and can turn the loss into NaN when it is averaged over zero items.
  evidence: batch_size=0, leaves=2
  fix (torch): DataLoader(ds, batch_size=bs, drop_last=True)  # and check len(ds) > 0
```

## Fixes

=== "PyTorch"

    ```python
    DataLoader(ds, batch_size=bs, drop_last=True)  # and check len(ds) > 0
    ```

=== "TensorFlow"

    ```python
    ds = ds.filter(lambda x, y: tf.shape(y)[0] > 0)  # or check the filter
    ```

=== "JAX"

    ```python
    batches = (b for b in batches if len(jax.tree_util.tree_leaves(b)[0]))
    ```

## Configuration

Set options per check with `dg.configure(checks={"empty_batch": {...}})` or
`dg.Session(checks={"empty_batch": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |

Disable the check with `dg.configure(disable=["empty_batch"])`.

## Known false positives

None known.
