# `nonfinite`: Non-finite values in batch

## What it detects

| code | severity | when |
|---|---|---|
| `nonfinite` | error | NaN or Inf in any float leaf |

## Why it hurts

A single NaN or Inf in an input propagates through every layer it touches. The loss becomes NaN, gradients become NaN and the weights are destroyed in one optimizer step; with gradient scaling or clipping the step may instead be skipped silently, so the run continues while learning nothing from those batches. Typical sources are division by zero in normalization (std of 0), log of 0, corrupt files and missing values in tabular data.

## Example finding

```text
DataGuard [error] nonfinite: NaN or Inf values in input (train, step 1, leaf '0')
  Leaf '0' contains NaN or Inf values (0.01% of values, in 1 inspected item(s)). One non-finite input turns the loss and gradients into NaN and can wipe out the weights in a single step, or make mixed-precision training skip steps without telling you.
  evidence: leaf=0, nonfinite_fraction=8.1e-05, nan_count=1, inf_count=0, items_affected=1, items_inspected=16, first_step=1
  fix (torch): bad = ~torch.isfinite(x).flatten(1).all(1)
    print('rows with NaN/Inf:', bad.nonzero().flatten())  # repair them at the source
```

## Fixes

=== "PyTorch"

    ```python
    bad = ~torch.isfinite(x).flatten(1).all(1)
    print('rows with NaN/Inf:', bad.nonzero().flatten())  # repair them at the source
    ```

=== "TensorFlow"

    ```python
    ds = ds.filter(lambda x, y: tf.reduce_all(tf.math.is_finite(x)))
    # better: fix the rows upstream; tf.debugging.check_numerics(x, 'input') to locate
    ```

=== "JAX"

    ```python
    bad = ~jnp.isfinite(x).reshape(len(x), -1).all(1)
    # repair the rows upstream; jax.config.update('jax_debug_nans', True) to locate
    ```

## Configuration

Set options per check with `dg.configure(checks={"nonfinite": {...}})` or
`dg.Session(checks={"nonfinite": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |

Disable the check with `dg.configure(disable=["nonfinite"])`.

## Known false positives

Intentional NaN placeholders (e.g. masked targets encoded as NaN) are reported. Exclude such leaves with `spec={'leaf': 'ignore'}`.
