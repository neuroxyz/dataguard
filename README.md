# DataGuard

DataGuard catches silent data-pipeline bugs while your model trains, in PyTorch, TensorFlow and
JAX. It wraps your existing data loader, inspects a sample of real batches as they flow, and
reports problems such as unscaled pixels, label misalignment, train/validation overlap or
tokenizer mismatches with a plain-English explanation and a suggested fix.

**Status: work in progress.** The API is not usable yet.
