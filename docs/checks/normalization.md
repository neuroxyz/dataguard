# `normalization`: Input scaling and normalization

## What it detects

| code | severity | when |
|---|---|---|
| `pixels_not_scaled` | error | float images with values up to 255 |
| `scaled_not_normalized` | info (warning with `expect_normalized=True`) | images in [0, 1] with natural-photo channel statistics |
| `double_normalization` | warning | values never above 1/255, or channel statistics far from one normalization |
| `constant_input` | warning | an image or tabular leaf with zero variance |

## Why it hurts

Networks are initialized and tuned for inputs of roughly zero mean and unit variance. Raw [0, 255] pixels saturate activations and make the effective learning rate hundreds of times too large; inputs normalized twice are squeezed or stretched far from that range; a constant input carries no information at all. None of these crash: the model just trains worse or not at all.

## Example finding

```text
DataGuard [error] normalization: Pixels are not scaled (train, step 2, leaf '0')
  Float image '0' has values up to 255.0, i.e. raw [0, 255] pixels. Inputs about 100x larger than expected saturate activations and blow up early gradients, so the model trains much worse than it should without any error being raised.
  evidence: leaf=0, min=0.0, max=255.0, channel_mean=[121.3171, 115.1607, 102.677], channel_std=[52.9763, 50.29, 55.8775], batches=4
  fix (torch): transforms.Compose([transforms.ToTensor(),  # uint8 [0,255] -> float [0,1]
                        transforms.Normalize(mean, std)])
```

## Fixes

=== "PyTorch"

    ```python
    transforms.Compose([transforms.ToTensor(),  # uint8 [0,255] -> float [0,1]
                        transforms.Normalize(mean, std)])
    ```

=== "TensorFlow"

    ```python
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    ```

=== "JAX"

    ```python
    x = jnp.asarray(x, jnp.float32) / 255.0
    ```

## Configuration

Set options per check with `dg.configure(checks={"normalization": {...}})` or
`dg.Session(checks={"normalization": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `unscaled_max` | `2.0` |
| `scaled_mean_range` | `(0.3, 0.6)` |
| `scaled_std_range` | `(0.2, 0.35)` |
| `double_norm_std` | `0.35` |
| `double_norm_mean` | `0.25` |
| `expect_normalized` | `False` |

Disable the check with `dg.configure(disable=["normalization"])`.

## Known false positives

Models that normalize inside the network legitimately receive [0, 1] or even [0, 255] inputs; the [0, 1] case is only `info`. Datasets with unusual statistics (medical, satellite) can look doubly normalized.
