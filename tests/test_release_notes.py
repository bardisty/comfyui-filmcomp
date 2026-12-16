"""Tests for .github/scripts/release_notes.py, which turns CHANGELOG.md into GitHub release notes."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("tomllib", reason="release_notes.py reads pyproject.toml with tomllib (Python 3.11+); CI runs 3.12")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("release_notes", ROOT / ".github" / "scripts" / "release_notes.py")
rn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rn)

CHANGELOG = """# Changelog

Intro text.

## 0.7.0: Elements with alpha

### Before you update

- Reload example 01.

### New

- **Write Video** writes elements.

```text
## 9.9.9: a heading inside a fence is not a section
```

## 0.6.1

### Before you update

- Nothing to do.

## 0.6.0: Older

Body without the heading.
"""

GENERATED = """## What's Changed
* fix: one thing by @someone in https://github.com/o/r/pull/1
* feat: another by @someone in https://github.com/o/r/pull/2


**Full Changelog**: https://github.com/o/r/compare/v0.6.1...v0.7.0"""


def test_finds_the_section_and_its_title():
    section = rn.find_section(CHANGELOG, "0.7.0")
    assert section.title == "Elements with alpha"
    assert section.body.startswith("### Before you update\n\n- Reload example 01.")
    assert "### New" in section.body
    assert "0.6.1" not in section.body


def test_a_heading_inside_a_code_fence_neither_ends_nor_starts_a_section():
    section = rn.find_section(CHANGELOG, "0.7.0")
    assert "## 9.9.9: a heading inside a fence" in section.body
    assert section.body.endswith("```")
    assert rn.find_section(CHANGELOG, "9.9.9") is None


def test_a_heading_without_a_title():
    section = rn.find_section(CHANGELOG, "0.6.1")
    assert section.title == ""
    assert rn.release_title(section, "0.6.1") == "v0.6.1"
    assert rn.release_title(rn.find_section(CHANGELOG, "0.7.0"), "0.7.0") == "v0.7.0: Elements with alpha"


def test_crlf_and_a_v_prefix_read_the_same():
    crlf = CHANGELOG.replace("\n", "\r\n").replace("## 0.7.0", "## v0.7.0")
    assert rn.find_section(crlf, "0.7.0") == rn.find_section(CHANGELOG, "0.7.0")


def test_problems():
    assert rn.problems(rn.find_section(CHANGELOG, "0.7.0"), "0.7.0") == []
    assert rn.problems(rn.find_section(CHANGELOG, "0.6.1"), "0.6.1") == []
    assert "no section for 0.8.0" in rn.problems(rn.find_section(CHANGELOG, "0.8.0"), "0.8.0")[0]
    assert "no \"### Before you update\"" in rn.problems(rn.find_section(CHANGELOG, "0.6.0"), "0.6.0")[0]
    empty = rn.Section("", "### Before you update\n\n### New\n\n- Something.")
    assert "is empty" in rn.problems(empty, "1.0.0")[0]
    # a sample heading inside a code fence is not the section's own heading, and doesn't end it either
    fenced = rn.Section("", "### New\n\n```markdown\n### Before you update\n\n- Reload example 01.\n```")
    assert "no \"### Before you update\"" in rn.problems(fenced, "1.0.0")[0]
    sample = rn.Section("", "### Before you update\n\n```markdown\n### New\n```\n\n### New\n\n- Something.")
    assert rn.problems(sample, "1.0.0") == []
    # a shorter fence inside a longer one doesn't close it
    nested = rn.Section("", "### New\n\n~~~~\n```markdown\n### Before you update\n\n- Reload.\n```\n~~~~")
    assert "no \"### Before you update\"" in rn.problems(nested, "1.0.0")[0]


def test_a_shorter_fence_inside_a_longer_one_neither_ends_nor_starts_a_section():
    changelog = ("## 0.7.2: Nested\n\n### Before you update\n\n- Nothing to do.\n\n````\n```markdown\n"
                 "## 0.0.1: inside\n```\n````\n\nAfter the sample.\n\n## 0.7.1\n\n- Older.")
    section = rn.find_section(changelog, "0.7.2")
    assert section.body.endswith("After the sample.")
    assert rn.find_section(changelog, "0.0.1") is None
    assert rn.fenced(["````", "```", "## x", "```", "````", "## y"]) == [True] * 5 + [False]


def test_the_pull_request_list_is_folded_under_the_notes():
    notes = rn.release_notes(rn.find_section(CHANGELOG, "0.6.1"), GENERATED)
    assert notes == (
        "### Before you update\n\n- Nothing to do.\n\n"
        "<details>\n<summary>Pull requests in this release</summary>\n\n"
        "* fix: one thing by @someone in https://github.com/o/r/pull/1\n"
        "* feat: another by @someone in https://github.com/o/r/pull/2\n\n"
        "</details>\n\n"
        "**Full Changelog**: https://github.com/o/r/compare/v0.6.1...v0.7.0\n"
    )


def test_no_pull_requests_leaves_only_the_compare_link():
    assert rn.fold_generated("**Full Changelog**: https://x/compare/a...b") == "**Full Changelog**: https://x/compare/a...b"
    assert rn.fold_generated("") == ""


def test_main_check_and_notes(tmp_path, capsys):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG, encoding="utf-8")
    generated = tmp_path / "generated.md"
    generated.write_text(GENERATED, encoding="utf-8")
    out, title = tmp_path / "notes.md", tmp_path / "title.txt"

    assert rn.main(["check", "--version", "0.7.0", "--changelog", str(changelog)]) == 0
    assert rn.main(["check", "--version", "v0.7.0", "--changelog", str(changelog)]) == 0
    assert rn.main(["check", "--version", "0.8.0", "--changelog", str(changelog)]) == 1
    assert "::error file=CHANGELOG.md::" in capsys.readouterr().out

    args = ["--generated", str(generated), "--out", str(out), "--title-out", str(title)]
    assert rn.main(["notes", "--version", "0.7.0", "--changelog", str(changelog), *args]) == 0
    assert title.read_text(encoding="utf-8") == "v0.7.0: Elements with alpha"
    assert out.read_text(encoding="utf-8").startswith("### Before you update")
    # no usable section: nothing is written and the release step fails
    assert rn.main(["notes", "--version", "0.6.0", "--changelog", str(changelog), *args[:2],
                    "--out", str(tmp_path / "x.md"), "--title-out", str(tmp_path / "x.txt")]) == 1
    assert not (tmp_path / "x.md").exists()


def test_the_repo_changelog_has_notes_for_the_current_version():
    version = rn.project_version(ROOT / "pyproject.toml")
    section = rn.find_section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    assert rn.problems(section, version) == []
