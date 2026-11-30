# FAQ

**Does DataGuard change my batches?**
No. Wrappers yield the very same objects (or equal values in Keras mode) in the same order.
Inspection works on a small copy of a few items.

**How much does it slow training down?**
Inspection runs on a background thread on a sample of batches and items. The benchmark reports
the measured epoch-time overhead for each framework; Keras `fit` mode costs the most because
batches go through a Python generator.

**Can DataGuard crash my training run?**
Not in `warn` or `silent` mode. Internal failures are caught, logged once, and the failing
check is disabled. Only `mode="raise"` raises, on purpose, on the first error.

**Why did a check say nothing about a bug I know is there?**
Most checks need evidence from several batches, and some need two epochs or two validation
passes (`val_augmentation`, `label_consistency`). Inputs that change every epoch (random
augmentation) cannot be tracked by exact fingerprints. See
[KNOWN_LIMITATIONS](https://github.com/OWNER/dataguard/blob/main/benchmarks/KNOWN_LIMITATIONS.md)
for measured misses.

**A warning is wrong for my data. How do I silence it?**
Disable the check (`dg.configure(disable=["labels"])`), tune its threshold
(`dg.configure(checks={"labels": {"sorted_min_batches": 10}})`), or mark a leaf as
`ignore` with `spec`.

**Where do findings go?**
To the `dataguard` logger, to `session.findings`, and to `session.summary()`,
`session.to_json()` and `session.to_html()` (a single self-contained file).

**Does it work with Hugging Face, Lightning, Keras 3, grain...?**
DataGuard wraps the loader object, not the training framework. Hugging Face `BatchEncoding`
batches are mappings and work as dicts; a Lightning `DataModule`'s loaders can be wrapped in
`train_dataloader()`; grain loaders are iterables.

**Does it send data anywhere?**
No. Everything runs in-process; findings contain only small statistics, never raw data.

**PyTorch DataLoader workers crash when TensorFlow or JAX is imported in the same process.**
That is a fork-safety issue of those libraries, unrelated to DataGuard. Use
`multiprocessing_context="spawn"` for the DataLoader.
