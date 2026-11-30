# Examples

Each script trains a small model on CPU in under three minutes and contains one deliberate
bug, marked `# BUG`, that DataGuard reports while it trains.

| script | framework | deliberate bug | reported by |
|---|---|---|---|
| `torch_cifar.py` | PyTorch | validation reuses the random training transform | `val_augmentation` |
| `keras_fit.py` | TensorFlow / Keras `fit` | validation images not rescaled to [0, 1] | `split_drift` |
| `tf_custom_loop.py` | TensorFlow custom loop | features and labels shuffled separately, then zipped | `label_consistency` |
| `jax_flax_mnist.py` | JAX + Flax | pixels cast to float but not divided by 255 | `normalization` |
| `hf_text_classification.py` | PyTorch + Hugging Face `tokenizers` | model vocabulary smaller than the tokenizer's | `tokenizer` |

```bash
pip install "dataguard-ml[torch]" && python examples/torch_cifar.py
pip install "dataguard-ml[tf]" && python examples/keras_fit.py
pip install "dataguard-ml[jax]" flax optax && python examples/jax_flax_mnist.py
```

`notebooks/` holds Colab-ready versions of the PyTorch, TensorFlow and JAX examples.
