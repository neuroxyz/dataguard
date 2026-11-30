# `split_drift`: Train/validation preprocessing drift

## What it detects

| code | severity | when |
|---|---|---|
| `value_range` | error | value spans differ by more than 10x |
| `channel_order` | error | val matches train much better with channels reversed |
| `normalization_differs` | warning | channel means or stds differ significantly |
| `token_length` | warning | mean token length differs by > 20% |
| `pad_side` | warning | train and val padded on different sides |
| `unseen_classes` | info | val classes never seen in training |

## Why it hurts

Training and validation must be preprocessed identically. A validation pipeline that forgets to normalize, loads images as BGR, uses a different tokenizer setting or maps classes differently makes validation scores meaningless: a good model looks bad, so you tune the wrong things. DataGuard compares per-channel statistics, value ranges, token lengths, padding side and label sets between splits.

## Example finding

```text
DataGuard [error] split_drift: Channel order differs between train and val (val, step 8, leaf '0')
  The val channel means match training far better after reversing the channels, so channel order differs between train and val (RGB vs BGR). The model sees swapped colors at evaluation time, which lowers scores for no real reason.
  evidence: split=val, leaf=0, train_range=[-2.117904, 2.64], val_range=[-2.117904, 2.64], train_channel_mean=[0.0162, 0.0202, 0.0268], val_channel_mean=[-0.3451, -0.0135, 0.3424], z_identity=25.973797, z_reversed=26.734125, corr_z_identity=8.011129, corr_z_reversed=2.213997
  fix (torch): img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)  # in the val loader too
```

## Fixes

=== "PyTorch"

    ```python
    normalize = transforms.Normalize(mean, std)  # one object, used by BOTH pipelines
    train_tf = Compose([..., ToTensor(), normalize]); val_tf = Compose([..., ToTensor(), normalize])
    ```

=== "TensorFlow"

    ```python
    def preprocess(x): return (tf.cast(x, tf.float32) / 255 - mean) / std  # train & val
    ```

=== "JAX"

    ```python
    def preprocess(x): return (x / 255.0 - mean) / std  # call it for train AND eval
    ```

## Configuration

Set options per check with `dg.configure(checks={"split_drift": {...}})` or
`dg.Session(checks={"split_drift": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `min_items` | `200` |
| `z_threshold` | `3.0` |
| `abs_threshold` | `0.1` |
| `std_ratio` | `1.5` |
| `range_ratio` | `10.0` |
| `bgr_z` | `5.0` |
| `bgr_improvement` | `3.0` |
| `length_ratio` | `0.2` |
| `min_label_items` | `1000` |

Disable the check with `dg.configure(disable=["split_drift"])`.

## Known false positives

Small validation sets with many tabular features can show a feature drifting by chance; see KNOWN_LIMITATIONS for the measured rate.
