# Releasing CSAI-M

Maintain one source tree in https://github.com/AdaneNT/CSAI-M and build PyPI
distributions from that tree. A GitHub ZIP download has no Git history; copy
reviewed changes into a clone of the existing repository before committing.
The package version is defined only in `csai/__init__.py`; setuptools reads it
without importing the scientific dependencies during a build.

## Release scope

- Distribution: `csai-m`; import: `csai`; prepared version: `0.5.0`.
- Python 3.10–3.12, retaining the existing NumPy `<2` dependency.
- The existing academic, non-commercial license is preserved. Its metadata
  identifier is `LicenseRef-Academic-NonCommercial`; the full LICENSE is bundled.
- Use a separate environment from the original CSAI package, which also owns
  the `csai` import directory. This release preserves existing import statements.
- Preparing or building archives does not publish them. Repository URLs may
  remain inaccessible to readers while the GitHub repository is private.

## Build and validate

Run these commands from the repository root in a fresh Python 3.10–3.12 virtual
environment. On Windows, activate `.venv\Scripts\activate` instead.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip build twine
python -m build
python -m twine check --strict dist/*
python -m pip install dist/csai_m-0.5.0-py3-none-any.whl
python -m pip check
python -I -m unittest discover -s tests -v
```

Start with an empty `dist` directory, or move previous build artifacts elsewhere
before building. `python -m build` creates the source archive and then builds the
wheel from that archive. The `-I` test invocation excludes the checkout from the
Python import path, so the tests exercise the installed wheel.

Check optional features in the same environment:

```bash
python -m pip install 'dist/csai_m-0.5.0-py3-none-any.whl[text,plot]'
python -m pip check
python -I scripts/smoke_optional.py
```

This smoke check runs real UMAP training and held-out transformation, scores
clusters, renders a plot, and imports Sentence Transformers. It does not download
MiniLM or 20 Newsgroups. To exercise the full text pipeline separately, run
`python example_usage.py`; this downloads a model and dataset and can take time.
The `notebook` extra installs JupyterLab and can be combined with `text`.

The GitHub `Package checks` workflow checks installed wheels on Python
3.10–3.12 on Linux and Python 3.11 on macOS and Windows, plus optional dependencies
on Linux. Wait for those jobs to pass before a public release. The workflow
does not upload packages.

## TestPyPI rehearsal

First confirm that you control the intended `csai-m` project name on the chosen
index. A name missing from search results is not a guarantee that it can be
registered. TestPyPI and PyPI use separate accounts and project namespaces.
Use an API token through Twine's credential prompt; do not put tokens in files
committed to GitHub.

The following command makes the archives public on TestPyPI; run it only when
ready to publish a test release:

```bash
python -m twine upload --repository testpypi dist/*
```

To check the uploaded artifact in another fresh Python 3.10–3.12 environment,
install its base dependencies from PyPI, then fetch only CSAI-M from TestPyPI:

```bash
python -m pip install 'numpy>=1.23,<2' 'pandas>=1.5,<3' 'scikit-learn>=1.2,<1.8' 'scipy>=1.9'
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps 'csai-m==0.5.0'
python -m pip check
python -I -m unittest discover -s tests -v
```

## Publish the reviewed release

Ensure the README's installation instructions match the release version, the
GitHub checks have passed, and both artifacts contain the correct license and
metadata. Upload the same reviewed artifacts:

```bash
python -m twine upload dist/*
```

Then install `csai-m==0.5.0` from PyPI in a clean environment and repeat the tests.
Tag the matching source commit as `v0.5.0` in GitHub. Once publication succeeds,
update the README's "After version 0.5.0 is published" wording. Subsequent releases
need a new version; uploaded filenames cannot be reused. Keep release artifacts
out of Git commits.

References: [Python packaging guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/),
[TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/), and
[Twine](https://twine.readthedocs.io/).
