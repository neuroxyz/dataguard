# `tokenizer`: Tokenizer and model agreement

## What it detects

| code | severity | when |
|---|---|---|
| `id_out_of_range` | error | token ids < 0 or >= vocab_size |
| `high_unk_rate` | warning | more than 5% unknown tokens |
| `pad_id_mismatch` | warning | edge padding uses a different id than pad_id |
| `missing_bos` | warning | more than half the rows lack bos_id at the first position |

## Why it hurts

A tokenizer that does not match the model produces ids the embedding table was not trained for. Ids beyond the vocabulary crash on CPU but can silently read garbage memory on some accelerators; a wrong tokenizer floods the input with unknown tokens; a pad id the model does not know means padding is treated as text; and a missing BOS token shifts every position the model was pretrained on.

## Example finding

```text
DataGuard [error] tokenizer: Token ids outside the vocabulary (train, step 0, leaf 'input_ids')
  Token ids in 'input_ids' range 0..999 but the vocabulary has 500 ids. This is the classic tokenizer/model mismatch: the embedding lookup goes out of bounds, which can read garbage instead of failing on accelerators. For Hugging Face models call resize_token_embeddings after adding tokens.
  evidence: leaf=input_ids, min_id=0, max_id=999, vocab_size=500, fraction_bad=0.273438
  fix (torch): model.resize_token_embeddings(len(tokenizer))  # Hugging Face, after adding tokens
    # or load the tokenizer that matches the checkpoint
```

## Fixes

=== "PyTorch"

    ```python
    model.resize_token_embeddings(len(tokenizer))  # Hugging Face, after adding tokens
    # or load the tokenizer that matches the checkpoint
    ```

=== "TensorFlow"

    ```python
    model.resize_token_embeddings(len(tokenizer))  # or Embedding(input_dim=vocab_size)
    ```

=== "JAX"

    ```python
    # Flax: make nn.Embed(num_embeddings=len(tokenizer)) and reload matching weights
    ```

## Configuration

Set options per check with `dg.configure(checks={"tokenizer": {...}})` or
`dg.Session(checks={"tokenizer": {...}})`. Watcher options such as `num_classes`, `pad_id` or
`expect_normalized` are passed to `dg.watch(...)`.

| option | default |
|---|---|
| `min_batches` | `3` |
| `unk_rate` | `0.05` |
| `pad_row_fraction` | `0.3` |
| `bos_missing_fraction` | `0.5` |

Disable the check with `dg.configure(disable=["tokenizer"])`.

## Known false positives

`pad_id_mismatch` needs `pad_id`; if the data has long runs of a repeated token at the edges it can be mistaken for padding.
