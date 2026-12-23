# Contributing

Bug reports, fixes, and improvements are welcome. If you plan a larger change, open an issue first to discuss the approach with the maintainer.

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
ruff check --select F,E9 __init__.py filmcomp tests .github

# Frontend ES module syntax
for f in web/*.js; do cp "$f" "/tmp/$(basename "$f" .js).mjs" && node --check "/tmp/$(basename "$f" .js).mjs"; done
```

CI runs the tests three times: with the newest packages on Linux and on Windows, and with the oldest versions the pack supports (Python 3.10, PyAV 17.1, NumPy 1.25 and torch 2.7). When a pull request changes the pack or its examples, CI also runs the [ComfyUI compatibility tests](.github/workflows/comfyui-compat-tests.yml) on the newest ComfyUI and on the oldest one that `requires-comfyui` in `pyproject.toml` allows. [`comfyui-compat.yml`](.github/workflows/comfyui-compat.yml) runs them once a day too and keeps an issue open while they fail. When you raise one of these minimums, update [`ci.yml`](.github/workflows/ci.yml) or `pyproject.toml` with it.

The required `checks` job passes only when all of these do. Pin GitHub Actions to full commit SHAs with the release tag in a comment. Dependabot keeps them up to date.

If you change Python dependencies, update both `requirements.txt` and `[project].dependencies` in `pyproject.toml` (a test verifies they match).

## Node help pages

ComfyUI shows `web/docs/<node id>.md` under **Node Info**. Those pages are generated. Each has the node's part of `docs/nodes.md` and a list of its inputs and outputs from their tooltips. After changing any of these, run:

```bash
python tests/node_help.py
```

A test fails while a page is out of date. Describe a new node in `docs/nodes.md` first, as a list item or a section with its name.

## Example footage

Put each workflow JSON and its matching JPG thumbnail in `example_workflows/`. Use the same base name for both files so the template browser can pair them.

When an example opens, `web/samples.js` copies the files listed under `extra.filmcomp_samples` from `example_workflows/media/` into `ComfyUI/input/`. It leaves existing files untouched. Give each Load Video or Load Image node one entry. Keep the file path relative to `example_workflows/`.

```json
{"nodeId": 1, "widget": "file", "file": "media/traffic.mp4"}
```

When you add or change a loader, update its entry. Keep loaders in the top-level graph: the hook doesn't look inside subgraphs. `tests/test_example_samples.py` checks that every loader has its entry, that the package ships every listed file and nothing unused, and that the footage stays under 8 MB a file and 35 MB in all, since every Manager install and update downloads it.

## Shared example

Example 09 mirrors [MiniMax H3 Pro Example 12](https://github.com/bardisty/comfyui-minimax-h3-pro/blob/main/example_workflows/12_santa_swap_and_film_composite.json). Edit the workflow and media in MiniMax H3 Pro, then run `python .github/scripts/sync_filmcomp_example.py` from that checkout. Add `--check` for a read-only comparison. The script expects sibling checkouts unless you pass `--filmcomp PATH`. Example 09 has its own FilmComp thumbnail, so keep that one instead of MiniMax H3 Pro's.

Example 09 lists no files under `extra.filmcomp_samples`. The sync brings MiniMax H3 Pro's own list instead, and that pack copies the clip from its own package, so `.comfyignore` leaves `example_workflows/media/dancer_1949.mp4` out of FilmComp's package. The clip stays in git for the README link.

## Color match benchmark

A change to the color match (`filmcomp/look.py`) that fixes one shot can cost another. Compare your branch with `main` and put the tables in the pull request:

```bash
python benchmarks/color_match.py --against main
```

It grades crops of the example footage with a known cast and saturation, and measures how close the match gets to the original. It takes a few minutes on the CPU.

## Pull requests

- Keep PRs focused on one change.
- Don't bump `version` in `pyproject.toml` in feature or fix PRs — releases are cut separately because merging a version bump publishes to the Comfy Registry and creates a GitHub Release.
- By contributing, you agree that your changes are licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)).

## Releases

A release is its own pull request, titled `chore: release X.Y.Z`. It bumps `version` in `pyproject.toml` and adds a section for that version at the top of [CHANGELOG.md](CHANGELOG.md). A test fails while the version in `pyproject.toml` has no section, so the two always land together; `python .github/scripts/release_notes.py check` runs the same check on its own. Merging runs all of CI on that commit. Only when it passes does [`release.yml`](.github/workflows/release.yml) publish to the Comfy Registry and create the GitHub release. The release's notes are the section, with GitHub's list of merged pull requests folded under it. To correct the notes later, edit the section in a pull request. Once it merges, the release page follows, for the current version only.

If CI fails, nothing is released. Merge a fix, then run the Release workflow by hand from the Actions tab. When the failure comes from ComfyUI and not from FilmComp, choose "release without the ComfyUI tests" there. "Dry run" does everything except publish.

Published releases are immutable: their tag and files can't change, and a deleted version number can't be used again. The title and notes stay editable. To add a cover image, edit the release on GitHub and drag the image onto the first line of the notes, instead of attaching it as a release file. Later updates from `CHANGELOG.md` keep it.

Start the section with one plain-text paragraph of at most 500 characters. Lead with the main change and mention any action people need to take. The Comfy Registry previews only the first two lines. The Release workflow sends this paragraph and a link to the full GitHub release. Later edits update the GitHub release only. To correct a published Registry entry, update its changelog through the Registry API.

Write the section for people updating the pack. Explain what they'll notice and what they have to do. Work from the bodies of the pull requests merged since the last release, `git diff --stat vPREVIOUS..HEAD`, and the example workflows that changed. Check the code when a pull request body and the code disagree. GitHub already lists the pull request titles below the notes.

```markdown
## X.Y.Z: A few words on the main change

One short summary paragraph without Markdown.

### Before you update

- What someone updating has to do: reload an example, download a model, rewire a node, or expect a changed default.
- When there's nothing to do, say so: "Nothing to do. Saved workflows load and run as before."

### New

- **Node Name** does something new. Name the input or format in code font, and say how to use it.

### Fixed

- **Node Name** no longer does the wrong thing.
```

- `### Before you update` is required, and the check fails without it. Leave out New or Fixed when there's nothing to put in it.
- Start each bullet with the node's name in bold. Say what users see, not how the code changed.
- One bullet per node or feature, however many pull requests touched it.
- Leave out fixes for bugs no release had, and changes users don't see, such as tests, CI and refactors.
- Name examples by number. List an example under "Before you update" only when reloading it changes what it does.
- Aim for about ten bullets.
- The words after the version go into the release title (`vX.Y.Z: ...`), which shows in the release list and in GitHub's notification email.
- Inside a section, use `###` and `####` headings. The next `##` heading ends the section.
