"""Bug-injection benchmark: detection rate, false positives and overhead of DataGuard.

Usage::

    python -m benchmarks.run --quick   # small subsets, 1 seed (well under 15 min on a laptop)
    python -m benchmarks.run --full    # 10k/20k-item subsets, 3 seeds

Results go to benchmarks/results/: results.json, results.md and overhead.png.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

import dataguard as dg
from benchmarks import data as data_mod
from benchmarks.bugs import BugSpec, PipelineConfig, applicable
from benchmarks.models import make_trainer
from benchmarks.pipelines import build

log = logging.getLogger("benchmarks")
RESULTS = Path(__file__).resolve().parent / "results"

SETTINGS: dict[str, dict[str, Any]] = {
    "quick": {
        "seeds": [0],
        "sizes": {"vision": (3000, 600), "text": (3000, 600), "tabular": (3000, 600)},
        "batch_size": 64,
        "epochs": 2,
        "overhead_repeats": 3,
        "overhead_items": 3000,
    },
    "full": {
        "seeds": [0, 1, 2],
        "sizes": {"vision": (10000, 2000), "text": (20000, 2000), "tabular": (10000, 2000)},
        "batch_size": 128,
        "epochs": 2,
        "overhead_repeats": 5,
        "overhead_items": 10000,
    },
}
FRAMEWORKS = ("torch", "tf", "jax")
RANK = {"info": 0, "warning": 1, "error": 2}


def watch_kwargs(framework: str, kind: str, d: data_mod.Data, cfg: PipelineConfig) -> dict:
    kw: dict[str, Any] = {"num_classes": d.num_classes, **cfg.extra_watch}
    if kind == "vision":
        kw["layout"] = "NCHW" if framework == "torch" else "NHWC"
    if kind == "text":
        kw.update(vocab_size=cfg.declared_vocab_size or d.meta["vocab_size"], pad_id=0)
    return kw


def run_one(framework: str, d: data_mod.Data, spec: BugSpec, seed: int, st: dict) -> dict:
    """Train with a (possibly buggy) pipeline under DataGuard and collect findings."""
    cfg = spec.apply(PipelineConfig(d.kind))
    train, val, tl, vl = build(d, cfg, framework, st["batch_size"], seed)
    sess = dg.Session(mode="silent", summary_on_exit=False)
    kw = watch_kwargs(framework, d.kind, d, cfg)
    wt = dg.watch(tl, role="train", session=sess, **kw)
    wv = dg.watch(vl, role="val", session=sess, **kw)
    vocab = cfg.declared_vocab_size or d.meta.get("vocab_size", 0)
    trainer = make_trainer(framework, d.kind, d.num_classes, vocab, seed)
    losses: list[float] = []
    error = None
    t0 = time.perf_counter()
    try:
        for epoch in range(st["epochs"]):
            train.set_epoch(epoch)
            val.set_epoch(epoch)
            for batch in wt:
                losses.append(trainer.train_step(batch))
            for batch in wv:
                trainer.eval_step(batch)
    except Exception as exc:  # A crash is a result too; DataGuard findings so far still count.
        error = f"{type(exc).__name__}: {exc}"[:300]
        log.debug(traceback.format_exc())
    seconds = time.perf_counter() - t0
    sess.flush(timeout=300)
    findings = sess.findings
    stats = sess.stats()
    sess.close()
    loud = [f for f in findings if RANK[f.severity] >= 1]
    hits = [f for f in loud if f.check_id == spec.expected_check]
    first = min(hits, key=lambda f: (f.split != "train", f.first_step)) if hits else None
    return {
        "framework": framework,
        "dataset": d.kind,
        "bug": spec.name,
        "seed": seed,
        "expected_check": spec.expected_check,
        "detected": bool(hits) if spec.expected_check else None,
        "first_step": first.first_step if first else None,
        "first_split": first.split if first else None,
        "warnings": [
            {
                "check": f.check_id,
                "code": f.code,
                "severity": f.severity,
                "split": f.split,
                "step": f.first_step,
                "confidence": round(f.confidence, 3),
            }
            for f in loud
        ],
        "info": sorted({f"{f.check_id}/{f.code}" for f in findings if f.severity == "info"}),
        "final_loss": float(np.mean(losses[-5:])) if losses else None,
        "training_error": error,
        "seconds": round(seconds, 2),
        "inspected": stats["inspected"],
        "skipped": stats["skipped"],
    }


# ------------------------------------------------------------------------------ overhead


def _epoch_time(framework: str, d: data_mod.Data, st: dict, use_dg: bool, mode: str) -> float:
    cfg = PipelineConfig(d.kind)
    train, _, tl, _ = build(d, cfg, framework, st["batch_size"], 0)
    trainer = make_trainer(framework, d.kind, d.num_classes, 0, 0)
    sess = dg.Session(mode="silent", summary_on_exit=False)
    kw = watch_kwargs(framework, d.kind, d, cfg)
    if mode == "keras":
        import tensorflow as tf

        model = trainer.model
        model.compile(
            tf.keras.optimizers.Adam(1e-3),
            tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        ds = dg.watch(tl, keras=True, session=sess, **kw) if use_dg else tl
        times: list[float] = []

        class Timer(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
                train.set_epoch(epoch)
                self.t = time.perf_counter()

            def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                times.append(time.perf_counter() - self.t)

        model.fit(ds, epochs=2, verbose=0, callbacks=[Timer()])
        sess.flush(timeout=300)
        sess.close()
        return times[-1]
    loader = dg.watch(tl, session=sess, **kw) if use_dg else tl
    elapsed = 0.0
    for epoch in range(2):  # epoch 0 warms up compilation and caches
        train.set_epoch(epoch)
        t0 = time.perf_counter()
        for batch in loader:
            trainer.train_step(batch)
        elapsed = time.perf_counter() - t0
    # Time until the training loop could continue; queued inspections finish on their own.
    sess.close()
    return elapsed


def device_name(framework: str) -> str:
    if framework == "torch":
        import torch

        return "gpu" if torch.cuda.is_available() else "cpu"
    if framework == "tf":
        import tensorflow as tf

        return "gpu" if tf.config.list_physical_devices("GPU") else "cpu"
    import jax

    return jax.default_backend()


def measure_overhead(frameworks: list[str], st: dict) -> list[dict]:
    d = data_mod.load("vision", st["overhead_items"], 64, seed=0)
    out = []
    for fw in frameworks:
        for mode in ["loop", "keras"] if fw == "tf" else ["loop"]:
            base, watched = [], []
            for _ in range(st["overhead_repeats"]):
                base.append(_epoch_time(fw, d, st, False, mode))
                watched.append(_epoch_time(fw, d, st, True, mode))
            b, w = statistics.median(base), statistics.median(watched)
            row = {
                "framework": fw,
                "mode": mode,
                "device": device_name(fw),
                "epoch_seconds_without": round(b, 3),
                "epoch_seconds_with": round(w, 3),
                "overhead_pct": round(100 * (w - b) / b, 1),
                "repeats": len(base),
                "items_per_epoch": len(d.y_train),
                "batch_size": st["batch_size"],
            }
            log.info(
                "overhead %s/%s: %.3fs -> %.3fs (%+.1f%%)", fw, mode, b, w, row["overhead_pct"]
            )
            out.append(row)
    return out


# ------------------------------------------------------------------------------ reporting


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "dataguard": dg.__version__,
    }
    for name in ("numpy", "torch", "tensorflow", "jax", "flax"):
        try:
            env[name] = __import__(name).__version__
        except Exception:
            env[name] = "not installed"
    return env


def save(
    out_dir: Path,
    mode: str,
    st: dict,
    sources: dict,
    started: float,
    runs: list[dict],
    overhead: list[dict],
    complete: bool,
) -> dict:
    """Write results.json; ``complete`` is False while the benchmark is still running."""
    results = {
        "mode": mode,
        "complete": complete,
        "settings": dict(st),
        "datasets": sources,
        "environment": environment(),
        "gpu_note": "no GPU available; all measurements on CPU"
        if all(o["device"] == "cpu" for o in overhead)
        else "see device column",
        "wall_seconds": round(time.time() - started, 1),
        "runs": runs,
        "overhead": overhead,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def release_framework_memory(framework: str) -> None:
    """Drop models, traced functions and compile caches kept alive between runs."""
    import gc

    if framework == "tf":
        import tensorflow as tf

        tf.keras.backend.clear_session()
    elif framework == "jax":
        import jax

        jax.clear_caches()
    gc.collect()


def write_markdown(results: dict, path: Path) -> None:
    from benchmarks.report import render_markdown

    path.write_text(render_markdown(results), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="small run, 1 seed (default)")
    size.add_argument("--full", action="store_true", help="full subsets, 3 seeds")
    p.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    p.add_argument("--datasets", default="vision,text,tabular")
    p.add_argument("--bugs", default="", help="comma-separated subset of bug names")
    p.add_argument("--skip-overhead", action="store_true")
    p.add_argument("--out", default=str(RESULTS))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    logging.getLogger("dataguard").setLevel(logging.ERROR)
    mode = "full" if args.full else "quick"
    st = SETTINGS[mode]
    frameworks = [f for f in args.frameworks.split(",") if f]
    only = {b for b in args.bugs.split(",") if b}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    runs, sources = [], {}
    for kind in args.datasets.split(","):
        n_train, n_val = st["sizes"][kind]
        for seed in st["seeds"]:
            d = data_mod.load(kind, n_train, n_val, seed=seed)
            sources[kind] = d.source
            for spec in applicable(kind):
                if only and spec.name not in only:
                    continue
                for fw in frameworks:
                    r = run_one(fw, d, spec, seed, st)
                    runs.append(r)
                    release_framework_memory(fw)
                    # Saved after every run so an interrupted benchmark keeps its results.
                    save(out_dir, mode, st, sources, started, runs, [], complete=False)
                    status = (
                        ("detected" if r["detected"] else "MISSED")
                        if r["expected_check"]
                        else f"{len(r['warnings'])} warnings"
                    )
                    log.info(
                        "%-6s %-8s %-28s seed=%d %-9s %.1fs%s",
                        fw,
                        kind,
                        spec.name,
                        seed,
                        status,
                        r["seconds"],
                        f"  ({r['training_error']})" if r["training_error"] else "",
                    )
    overhead = [] if args.skip_overhead else measure_overhead(frameworks, st)
    results = save(out_dir, mode, st, sources, started, runs, overhead, complete=True)
    write_markdown(results, out_dir / "results.md")
    if overhead:
        from benchmarks.report import plot_overhead

        plot_overhead(overhead, out_dir / "overhead.png")
    log.info("done in %.0fs; results in %s", results["wall_seconds"], out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
