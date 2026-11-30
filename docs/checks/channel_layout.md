# `channel_layout`: Image channel layout

## What it detects

| code | severity | when |
|---|---|---|
| `spatial_as_channels` | error | a channel-sized axis between two spatial axes |
| `layout_mismatch` | error | NCHW/NHWC differs from the declared `layout=` |
| `possible_bgr` | warning, confidence <= 0.5 | channel 0 darker than channel 2 in >= 90% of >= 10 batches (raw pixels only) |

## Why it hurts

A convolution happily runs on an image whose axes are in the wrong order when the shapes happen to fit, e.g. a (B, 224, 3, 224) tensor from a wrong permute, or an NHWC batch reshaped instead of transposed. The model then convolves over a mix of rows and colors and learns far less. Separately, images loaded with OpenCV are BGR; a model pretrained on RGB sees swapped colors and loses accuracy.

## Example finding

```text
DataGuard [error] channel_layout: Spatial and channel axes are mixed up (train, step 0, leaf '0')
  Image '0' has shape (16, 16, 3, 16): the channel-sized axis sits between the two spatial axes, which no framework uses. A wrong permute or reshape put it there, so convolutions mix image rows with colors and the model learns far less while training runs normally.
  evidence: leaf=0, shape=[16, 16, 3, 16], channel_axis_found=2
  fix (torch): x = x.permute(0, 2, 1, 3)  # check every permute/transpose: B, C, H, W
```

## Fixes

=== "PyTorch"

    ```python
    x = x.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW, which nn.Conv2d expects
    ```

=== "TensorFlow"

    ```python
    x = tf.transpose(x, [0, 2, 3, 1])  # NCHW -> NHWC, which Keras Conv2D expects
    ```

=== "JAX"

    ```python
    x = jnp.transpose(x, (0, 2, 3, 1))  # NCHW -> NHWC, which flax.linen.Conv expects
    ```

## Configuration

Set options per check with `dg.configure(checks={"channel_layout": {...}})` or
`dg.Session(checks={"channel_layout": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `bgr_min_batches` | `10` |
| `bgr_ratio` | `0.9` |
| `bgr_confidence` | `0.4` |

Disable the check with `dg.configure(disable=["channel_layout"])`.

## Known false positives

The BGR hint is a heuristic: genuinely blue-heavy datasets (sky, sea, underwater) trigger it. It never fires on normalized inputs; `split_drift` gives the reliable train-vs-val comparison.
