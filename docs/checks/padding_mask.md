# `padding_mask`: Padding and attention mask

## What it detects

| code | severity | when |
|---|---|---|
| `mask_on_padding` | error | mask = 1 on more than 1% of positions holding padding |
| `mask_inverted` | error | mask 0 on real tokens and 1 on padding |
| `mask_all_ones` | error | mask all ones although there is padding |
| `mixed_padding_side` | warning | left and right padding mixed |
| `right_padding_causal_lm` | warning | right padding in eval with `causal_lm=True` |
| `additive_mask` | info | a float mask with values other than 0/1 |

## Why it hurts

The attention mask tells the model which positions are padding. A mask that marks padding as real, is inverted, or is all ones lets attention and pooling mix pad embeddings into every representation, which quietly degrades accuracy and makes results depend on batch composition. Mixed padding sides break position handling, and right padding breaks batched generation in decoder-only models.

## Example finding

```text
DataGuard [error] padding_mask: Mask looks inverted (train, step 2, leaf 'attention_mask')
  The mask 'attention_mask' is 0 on real tokens and 1 on padding. The model attends only to padding and ignores the text, so it can learn little beyond sequence length.
  evidence: tokens=input_ids, mask=attention_mask, pad_positions=0.390625, pad_attended_fraction=0.390625, real_masked_fraction=0.931624
  fix (torch): mask = (input_ids != tokenizer.pad_token_id).long()  # 1 = real token, 0 = pad
```

## Fixes

=== "PyTorch"

    ```python
    mask = (input_ids != tokenizer.pad_token_id).long()  # 1 = real token, 0 = pad
    ```

=== "TensorFlow"

    ```python
    mask = tf.cast(input_ids != pad_id, tf.int32)  # 1 = real token, 0 = pad
    ```

=== "JAX"

    ```python
    mask = (input_ids != pad_id).astype(jnp.int32)  # 1 = real token, 0 = pad
    ```

## Configuration

Set options per check with `dg.configure(checks={"padding_mask": {...}})` or
`dg.Session(checks={"padding_mask": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `pad_attended_fraction` | `0.01` |
| `inverted_fraction` | `0.9` |
| `causal_lm` | `False` |

Disable the check with `dg.configure(disable=["padding_mask"])`.

## Known false positives

Packed sequences with no padding are skipped. With `pad_id` equal to `eos_id` the attended final EOS is allowed.
