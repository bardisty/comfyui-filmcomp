# Contributing

Bug reports, fixes, and improvements are welcome. If you plan a larger change, open an issue first so we can agree on the approach.

## Local setup

Unit tests run without a ComfyUI install (`tests/conftest.py` stubs the ComfyUI modules).

```bash
python -m venv .venv
# Windows
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt torch
# Linux / macOS
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt torch
```

## Checks

CI runs these checks on every pull request:

```bash
# Unit and property tests (--hypothesis-profile=ci matches CI)
python -m pytest tests --hypothesis-profile=ci

# Python syntax and undefined-name lint
ruff check --select F,E9 __init__.py filmcomp tests .github/comfyui-compat

# Frontend ES module syntax
for f in web/*.js; do cp "$f" "/tmp/$(basename "$f" .js).mjs" && node --check "/tmp/$(basename "$f" .js).mjs"; done
```

If you change Python dependencies, update both `requirements.txt` and `[project].dependencies` in `pyproject.toml` (a test verifies they match).

## Pull requests

- Keep PRs focused on one change.
- Don't bump `version` in `pyproject.toml` in feature or fix PRs — releases are cut separately because merging a version bump publishes to the Comfy Registry and creates a GitHub Release.
- By contributing, you agree that your changes are licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)).
