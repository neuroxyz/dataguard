# Configuration

## `dg.watch`

```python
loader = dg.watch(
    loader,
    role="train",  # "train", "val" or "test"
    spec=None,  # roles by path, e.g. {"image": "0", "label": "1"}
    num_classes=None,  # enables label range checks
    vocab_size=None,  # enables token id range checks
    pad_id=None,  # padding token id (inferred from the data if omitted)
    session=None,  # defaults to the current session
    keras=False,  # TensorFlow only: return a tf.data.Dataset for model.fit
    **options,  # bos_id, eos_id, unk_id, ignore_index, layout, causal_lm,
    # expect_normalized, soft_labels, multi_label
)
```

The wrapper yields exactly the batches the loader yields, in the same order, and forwards
attributes (`dataset`, `sampler`, `batch_size`, `element_spec`...) to the original.

### Roles and `spec`

Each leaf of a batch gets a role: `image`, `tokens`, `mask`, `label`, `tabular` or `ignore`.
DataGuard infers them from names (`input_ids`, `attention_mask`, `labels`, `pixel_values`...),
from position (in an `(x, y)` tuple the last element is the label) and from shapes and dtypes
(4-D float with 1 or 3 channels is an image, 2-D float is tabular). The inferred mapping is
logged once at INFO level. Override any of it with `spec`, in either direction:

```python
dg.watch(loader, spec={"image": "0", "label": "1"})  # role -> path
dg.watch(loader, spec={"inputs.ids": "tokens", "meta": "ignore"})  # path -> role
```

Paths are dotted: `"0"`, `"image"`, `"inputs.attention_mask"`. A spec naming a path that does
not exist is reported with the list of available paths.

## Sessions and `dg.configure`

All watched loaders report to a session. The default global session is created on first
use; change its settings with `dg.configure`:

```python
dg.configure(
    mode="warn",  # "warn" (log), "raise" (raise DataGuardError on errors), "silent"
    rich=True,  # pretty console output if rich is installed
    every=10,  # sampling: inspect every 10th batch after the first ones
    full_first=100,  # ... and every one of the first 100 batches
    checks={"labels": {"ignore_index": -1}},
    disable=["label_learnability"],
)
```

Use an explicit session to group loaders and get a summary at the end:

```python
with dg.Session(mode="warn") as session:
    train = dg.watch(train_loader, role="train")
    val = dg.watch(val_loader, role="val")
    fit(model, train, val)
# summary table printed here
session.to_html("dataguard.html")  # single self-contained file
session.to_json("dataguard.json")
```

## Sampling and cost

| option | default | meaning |
|---|---|---|
| `full_first` | 50 | inspect every batch for the first N steps of each watcher |
| `every` | 20 | afterwards inspect every N-th batch |
| `max_items` | 64 | at most this many items of a batch are inspected (seeded choice) |
| `max_seconds_per_check` | 0.05 | a check slower than this runs proportionally less often |
| `async_` | `True` | run checks on one background thread |
| `queue_size` | 4 | batches waiting for inspection; when full, batches are skipped, never waited for |
| `seed` | 0 | seed for item selection |
| `memory_budget_mb` | 200 | upper bound for fingerprint and feature stores (Session argument) |

Validation and test watchers are sampled by position within each pass, so every pass
inspects the same batches; that is what lets `val_augmentation` compare passes.

## Modes

- `warn`: each new finding is logged once on the `dataguard` logger (errors at ERROR,
  warnings at WARNING, info at INFO). Repeat sightings increase the finding's count.
- `raise`: like warn, and the first error-severity finding raises `dg.DataGuardError` on the
  training thread. Inspection runs inline in this mode.
- `silent`: nothing is logged; read `session.findings` or export a report.

DataGuard never raises in `warn` or `silent` mode. If a check itself fails, the error is
logged once as an internal DataGuard warning and that check is disabled for the rest of the
run.

## Per-check options

Each check page lists its options. Pass them through `checks=`:

```python
dg.configure(
    checks={
        "split_overlap": {"min_rate": 0.005},
        "label_learnability": {"min_items": 5000},
        "normalization": {"expect_normalized": True},
    }
)
```

All checks share `min_batches` (default 3): a symptom must appear in at least that many
inspected batches before it is reported, except for unambiguous ones such as NaN values or
out-of-range ids.
