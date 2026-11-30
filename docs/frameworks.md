# Frameworks

The same `dg.watch` call works everywhere; it picks the right wrapper from the object you
pass. Framework modules are imported only when a value of that framework is seen, so
`pip install dataguard-ml` needs nothing but numpy.

## PyTorch

```python
loader = dg.watch(DataLoader(ds, batch_size=64, shuffle=True), role="train", num_classes=10)
for epoch in range(epochs):
    loader.sampler.set_epoch(epoch)  # attributes are forwarded (DistributedSampler works)
    for x, y in loader:
        ...
```

- `len()`, iteration order, `num_workers`, `pin_memory`, `persistent_workers` and
  IterableDataset loaders behave exactly as without DataGuard.
- Only the inspected items of inspected batches are copied to the CPU
  (`index_select` on the device, then `.to("cpu")`); other batches are never touched, so no
  extra device synchronization happens. bfloat16 and float16 are upcast to float32 for
  inspection only.

### DistributedDataParallel

Every rank inspects its own batches; only rank 0 (per `torch.distributed.get_rank()`) logs
and prints. Pass the same `role` on every rank.

## TensorFlow

Custom training loop:

```python
ds = dg.watch(ds, role="train", num_classes=10)
for x, y in ds:
    train_step(x, y)
```

Keras `model.fit`:

```python
model.fit(dg.watch(train_ds, keras=True), validation_data=dg.watch(val_ds, role="val", keras=True))
```

With `keras=True` DataGuard returns a `tf.data.Dataset` built with
`Dataset.from_generator(..., output_signature=ds.element_spec)` (with the original cardinality
asserted and prefetching added), so `fit()` works unchanged. Batches pass through a Python
generator, which costs some of tf.data's pipelining; see the benchmark for the measured
overhead. Ragged tensors are inspected as padded arrays plus a derived mask; sparse tensors
are skipped with an `info` finding.

### tf.distribute

Datasets from `strategy.experimental_distribute_dataset` are accepted. Only the first local
replica's values are inspected, so no cross-replica communication is added. With
`keras=True`, pass the plain `tf.data.Dataset`; Keras distributes it itself.

## JAX

JAX has no standard loader, so `dg.watch` accepts any iterable or iterator of pytrees: grain
loaders, `tf.data` `.as_numpy_iterator()`, a PyTorch DataLoader feeding JAX, or a generator.

```python
batches = dg.watch(my_iterable, role="train", num_classes=10)
for batch in batches:
    state = train_step(state, batch)
```

- An iterator stays an iterator (`next()` works); an iterable stays re-iterable, and each
  `iter()` starts a new epoch.
- Leaf paths come from `jax.tree_util.tree_flatten_with_path`, so registered pytree nodes
  (flax structs) work.

### Multi-host

Only addressable shards are read (`jax.Array.addressable_shards`), so a process inspects its
own part of the batch and no cross-host gather is ever triggered. Only
`jax.process_index() == 0` reports.
