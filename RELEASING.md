# Releasing

DataGuard is published on PyPI as `dataguard-ml` (import name `dataguard`). Releases are
built and uploaded by `.github/workflows/release.yml` with PyPI trusted publishing, so no
API token is stored anywhere.

## One-time setup

The main repository is <https://github.com/neuroxyz/dataguard>. Releases, issues and pull
requests live there; GitLab holds a read-only mirror (see below).

1. Create the GitHub organization `neuroxyz` and an empty repository `dataguard` (no README
   or license; the repository already has both), then push:
   `git remote add origin git@github.com:neuroxyz/dataguard.git && git push -u origin main`.
2. On <https://pypi.org/manage/account/publishing/> add a *pending publisher*:
   project `dataguard-ml`, owner `neuroxyz`, repository `dataguard`, workflow `release.yml`,
   environment `pypi`.
3. Do the same on <https://test.pypi.org/manage/account/publishing/> with environment
   `testpypi`.
4. In the GitHub repository settings create the environments `pypi` and `testpypi`
   (optionally with required reviewers), and enable GitHub Pages with "GitHub Actions" as
   the source for the documentation workflow. The docs are then served at
   <https://neuroxyz.github.io/dataguard/>.

### GitLab mirror

The GitLab project `neuroxyz/dataguard` only mirrors GitHub, so there is a single place
that runs CI and publishes:

1. Create the project `neuroxyz/dataguard` on GitLab, empty, and keep it in sync in one of
   two ways:
   - Pull mirroring (GitLab Premium, or a self-managed instance): Settings > Repository >
     Mirroring repositories, URL `https://github.com/neuroxyz/dataguard.git`, direction
     *Pull*. GitLab then follows GitHub on its own.
   - Free tier: let every push from your machine go to both remotes:
     ```bash
     git remote set-url --add --push origin git@github.com:neuroxyz/dataguard.git
     git remote set-url --add --push origin git@gitlab.com:neuroxyz/dataguard.git
     git push origin main --tags
     ```
     Changes merged on GitHub reach GitLab with your next push after `git pull`.
2. Settings > General > Visibility, project features and permissions: turn off Issues,
   Merge requests and CI/CD, and point the project description to the GitHub repository.
   Reports then end up in one place, and a second pipeline can never publish to PyPI.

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
Actions workflow; publishing from GitLab would need an equivalent `.gitlab-ci.yml` job. Without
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
