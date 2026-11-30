# Contributing to DataGuard

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install   # optional, runs ruff on each commit
```

Install a framework extra (`.[torch]`, `.[tf]` or `.[jax]`) to run its tests. Tests marked
`torch`, `tf` or `jax` are skipped when that framework is not installed.

## Before every commit

```bash
ruff check . && ruff format --check .
mypy
pytest
```

Do not commit if any of these fail.

## Guidelines

- `dataguard/core` and `dataguard/checks` depend only on numpy. Import torch, tensorflow and
  jax lazily, and only inside `dataguard/adapters` and `dataguard/wrappers`.
- Wrappers must never change, reorder, copy or drop batches, and must never raise in
  `mode="warn"`.
- Every new public function needs type hints, a docstring and a test.
- Comments explain why, not what.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `perf:`), in the imperative mood,
  with a subject under 72 characters.
