"""Top-level entry points: :func:`watch` and :func:`explain`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from dataguard.core.batchview import SPLITS
from dataguard.core.session import Session, get_session

T = TypeVar("T")


def watch(
    loader: Any,
    role: str = "train",
    spec: Mapping[str, Any] | None = None,
    num_classes: int | None = None,
    vocab_size: int | None = None,
    pad_id: int | None = None,
    session: Session | None = None,
    keras: bool = False,
    **options: Any,
) -> Any:
    """Wrap ``loader`` so DataGuard inspects the batches it yields.

    The returned object yields exactly the same batches, in the same order, as ``loader``.

    Args:
        loader: A ``torch.utils.data.DataLoader``, a ``tf.data.Dataset`` (or tf.distribute
            dataset), or any iterable or iterator of pytrees (the JAX path).
        role: The split the loader serves: ``"train"``, ``"val"`` or ``"test"``.
        spec: Optional roles, e.g. ``{"image": "0", "label": "1"}``.
        num_classes: Number of classes, for label range checks.
        vocab_size: Tokenizer vocabulary size, for token id checks.
        pad_id: Padding token id.
        session: Session to report to; defaults to the current session.
        keras: For TensorFlow, return a ``tf.data.Dataset`` usable with ``model.fit``.
        **options: More check options: ``bos_id``, ``eos_id``, ``unk_id``, ``ignore_index``,
            ``layout`` (``"NCHW"``/``"NHWC"``), ``causal_lm``, ``expect_normalized``,
            ``soft_labels``, ``multi_label``.

    Returns:
        A wrapper that behaves like ``loader``. For ``keras=True``, a ``tf.data.Dataset``.

    Raises:
        ValueError: If ``role`` is not a known split or ``keras=True`` is used without TF.
        TypeError: If ``loader`` is not iterable.
    """
    if role not in SPLITS:
        raise ValueError(f"role must be one of {SPLITS}, got {role!r}")
    sess = session or get_session()
    opts = {"num_classes": num_classes, "vocab_size": vocab_size, "pad_id": pad_id, **options}

    from dataguard.wrappers import tf as tf_wrapper
    from dataguard.wrappers import torch as torch_wrapper

    if torch_wrapper.is_torch_loader(loader):
        if keras:
            raise ValueError("keras=True is only for tf.data datasets")
        return torch_wrapper.watch_torch(loader, sess, role, spec, opts)
    if tf_wrapper.is_tf_dataset(loader):
        return tf_wrapper.watch_tf(loader, sess, role, spec, opts, keras)
    if keras:
        raise ValueError("keras=True is only for tf.data datasets")
    try:
        iter(loader)
    except TypeError:
        raise TypeError(
            f"dg.watch() needs a DataLoader, a tf.data.Dataset or an iterable, got "
            f"{type(loader).__name__}"
        ) from None
    from dataguard.wrappers import jax as jax_wrapper

    return jax_wrapper.watch_iterable(loader, sess, role, spec, opts)


def explain(check_id: str, file: Any = None) -> str:
    """Print and return a longer explanation of a check, its config and its fixes.

    Args:
        check_id: Id of a registered check, e.g. ``"split_overlap"``.
        file: Stream to print to; defaults to stdout. Pass ``False`` to only return the text.

    Returns:
        The explanation text.

    Raises:
        KeyError: If no check has that id; the message lists the known ids.
    """
    import sys
    import textwrap

    from dataguard.checks.base import registered_checks

    checks = registered_checks()
    if check_id not in checks:
        raise KeyError(f"unknown check {check_id!r}; known checks: {', '.join(sorted(checks))}")
    cls = checks[check_id]
    lines = [f"{cls.id}: {cls.title}", "", *textwrap.wrap(cls.description, 88)]
    config = {"min_batches": 3, **cls.default_config}
    lines += ["", "Config (dg.configure(checks={...}) or Session(checks={...})):"]
    lines += [f"  {k} = {v!r}" for k, v in config.items()]
    if cls.fixes:
        lines += ["", "Typical fixes:"]
        for fw, snippet in cls.fixes.items():
            lines.append(f"  [{fw}]")
            lines += [f"    {s}" for s in snippet.splitlines()]
    text = "\n".join(lines)
    if file is not False:
        print(text, file=file or sys.stdout)
    return text
