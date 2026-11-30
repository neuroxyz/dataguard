# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-11-30

### Added

- `dg.watch()`: one call that wraps a PyTorch `DataLoader`, a `tf.data.Dataset` (custom
  loops, Keras `fit` with `keras=True`, and `tf.distribute` datasets) or any iterable of JAX
  pytrees, yielding the same batches in the same order.
- Sessions with `warn`, `raise` and `silent` modes, a summary table, and JSON and
  self-contained HTML reports; `dg.configure()` for the default session.
- Sampling that inspects the first 50 batches and then every 20th, at most 64 items per
  batch, on a background thread with a bounded queue that never blocks training.
- Role inference for images, tokens, masks, labels and tabular leaves, with an optional
  `spec` override.
- Per-batch checks: `nonfinite`, `normalization`, `channel_layout`, `labels`, `tokenizer`,
  `padding_mask`, `empty_batch`.
- Cross-batch and cross-split checks: `split_overlap`, `val_augmentation`,
  `label_consistency`, `label_learnability`, `split_drift`, with bounded memory (default
  200 MB budget).
- `dg.explain(check_id)` for a longer explanation, configuration and fixes of any check.
- Distributed support: reporting from rank 0 only under DDP and from process 0 only in
  multi-host JAX, reading only addressable shards.
- Bug-injection benchmark over CIFAR-10, AG News and synthetic tabular data in all three
  frameworks, with detection, false-positive and overhead results.
- Documentation site, five runnable examples and three Colab notebooks.

[Unreleased]: https://github.com/OWNER/dataguard/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/OWNER/dataguard/releases/tag/v0.1.0
