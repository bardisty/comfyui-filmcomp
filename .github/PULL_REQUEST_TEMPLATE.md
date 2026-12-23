<!-- Title: short summary, e.g. "fix: keep the matte's soft edge in Composite to Plate".
     The GitHub release lists merged PR titles under its notes.
     A PR that bumps the version also adds that version's section to CHANGELOG.md, which becomes the release notes.
     See "Releases" in CONTRIBUTING.md. -->

## What and why



## Checklist

- [ ] `python -m pytest tests --hypothesis-profile=ci` passes
- [ ] `ruff check --select F,E9 __init__.py filmcomp tests .github` passes
- [ ] `python tests/node_help.py` was run (if a node, its tooltips or `docs/nodes.md` changed)
- [ ] The color match benchmark's tables are above (if `filmcomp/look.py` changed)
- [ ] Each `web/*.js` works in the classic canvas and Nodes 2.0 (if `web/` changed)
- [ ] `pyproject.toml` `version` is unchanged (unless this PR is cutting a release)
