# DataGuard

DataGuard catches silent data-pipeline bugs while your model trains, in PyTorch, TensorFlow
and JAX.

Wrap your loader with one call. DataGuard inspects a sample of the real batches as they flow,
on a background thread, and reports problems such as unscaled pixels, labels shuffled apart
from their inputs, validation items that also appear in training, or a tokenizer that does not
match the model, each with a plain-English explanation and a fix for your framework.

```python
import dataguard as dg

train_loader = dg.watch(train_loader, role="train", num_classes=10)
val_loader = dg.watch(val_loader, role="val", num_classes=10)
```

- [Quickstart per framework](frameworks.md)
- [Configuration](configuration.md)
- [All checks](checks/index.md)
- [FAQ](faq.md)
