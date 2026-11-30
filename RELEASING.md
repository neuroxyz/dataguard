# Releasing

DataGuard is published on PyPI as `dataguard-ml` (import name `dataguard`). Releases are
built and uploaded by `.github/workflows/release.yml` with PyPI trusted publishing, so no
API token is stored anywhere.

## One-time setup

1. Push the repository to GitHub and note `OWNER/REPO`.
2. Add the project URLs to `pyproject.toml` under `[project.urls]` (`Homepage`,
   `Documentation`, `Source`, `Changelog`) and a `repo_url` to `mkdocs.yml`.
3. On <https://pypi.org/manage/account/publishing/> add a *pending publisher*:
   project `dataguard-ml`, owner `OWNER`, repository `REPO`, workflow `release.yml`,
   environment `pypi`.
4. Do the same on <https://test.pypi.org/manage/account/publishing/> with environment
   `testpypi`.
5. In the GitHub repository settings create the environments `pypi` and `testpypi`
   (optionally with required reviewers), and enable GitHub Pages with "GitHub Actions" as
   the source for the documentation workflow.

## Every release

1. Make sure `main` is green: CI (`ci.yml`) runs ruff, mypy and the tests on Python 3.10 and
   3.12 for numpy only and for each framework extra.
2. Update `version` in `pyproject.toml` and `__version__` in `src/dataguard/__init__.py`, and
   move the "Unreleased" entries of `CHANGELOG.md` under the new version.
3. Optional dry run: tag a pre-release such as `v0.1.1rc1`. Tags with `a`, `b`, `rc` or
   `.dev` suffixes go to TestPyPI only. Check it with
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ dataguard-ml==0.1.1rc1`.
4. Tag the release, e.g. `git tag v0.1.1 && git push origin v0.1.1`. The workflow checks that
   the tag matches the package version, builds the sdist and wheel, runs `twine check`, and
   publishes to PyPI.

## Manual fallback

PyPI trusted publishing also supports GitLab CI/CD, but this repository only ships a GitHub
Actions workflow; hosting on GitLab needs an equivalent `.gitlab-ci.yml` job. Without
trusted publishing, build and upload from a clean checkout with a token kept in the
keyring, never in the repository:

```bash
python -m build
twine check --strict dist/*
twine upload dist/*
```

## Before the first upload

`python -m build` locally produces `dataguard_ml-<version>.tar.gz` and
`dataguard_ml-<version>-py3-none-any.whl`. The sdist contains only `src/`, `tests/`, the
README, license, changelog, contributing guide and `pyproject.toml`; check with
`tar tzf dist/*.tar.gz` that nothing else slipped in.
