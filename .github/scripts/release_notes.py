"""Release notes from CHANGELOG.md.

Every release has a section in CHANGELOG.md, added in the release PR together with the version bump:

    ## 0.7.0: A few words on the main change

    Summarize the main change and any steps people need to take when updating.

    ### Before you update

    - ...

The summary is also the version's changelog on the Comfy Registry, which shows it as plain text in one paragraph,
cut to two lines in its version list. So it has to read well alone, without Markdown.

Commands (the version defaults to the one in pyproject.toml):

    check     CHANGELOG.md has a section for the version, with a summary and a "### Before you update" heading. A
              test in tests/test_release_notes.py makes the same check, so a version bump can't merge without notes.
    notes     Write the release title and notes for the version: its section, then GitHub's generated list of merged
              PRs folded under it, then the compare link. release.yml runs this.
    registry  Write the version's Comfy Registry changelog: its summary on one line, then a link to its GitHub
              release. publish_action.yml runs this.

Preview a release's notes locally:

    gh api repos/OWNER/REPO/releases/generate-notes -f tag_name=v0.6.0 -f previous_tag_name=v0.5.2 --jq .body > generated.md
    python .github/scripts/release_notes.py notes --version 0.6.0 --generated generated.md --out notes.md --title-out title.txt
"""

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
VERSION_HEADING = re.compile(r"^##\s+v?(\d+\.\d+\.\d+)\s*(?::\s*(.*?))?\s*$")
SECTION_END = re.compile(r"^#{1,2}\s")
FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
FENCE_CLOSE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")
BEFORE_YOU_UPDATE = re.compile(r"^###\s+before you update\s*$", re.IGNORECASE)
SUBHEADING = re.compile(r"^#{1,3}\s")
GENERATED_HEADING = re.compile(r"^##\s+what's changed\s*$", re.IGNORECASE)
FULL_CHANGELOG = re.compile(r"^\*\*Full Changelog\*\*")


# Catch common formatting while allowing input names like deliver_at_source_resolution.
MARKDOWN = re.compile(
    r"\*\*|__|~~|`|\]\(|<[a-zA-Z/!]|(?<!\w)([*_])(?=\S).+?\1(?!\w)|^\s*(?:[-*+>]|#{1,6}|\d+[.)])\s",
    re.MULTILINE,
)
SUMMARY_LIMIT = 500


class Section(NamedTuple):
    title: str  # the words after the version in its heading, or ""
    body: str


def project_version(pyproject: Path) -> str:
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def fenced(lines: list[str]) -> list[bool]:
    """For each line, whether it is a code fence line or inside a fence. As in CommonMark, a fence closes only on a
    line of the same character repeated at least as many times, so a shorter fence inside a longer one stays inside."""
    out, opener = [], None
    for line in lines:
        if opener is None:
            match = FENCE_OPEN.match(line)
            opener = match.group(1) if match else None
            out.append(opener is not None)
        else:
            match = FENCE_CLOSE.match(line)
            if match and match.group(1)[0] == opener[0] and len(match.group(1)) >= len(opener):
                opener = None
            out.append(True)
    return out


def find_section(changelog: str, version: str) -> Section | None:
    """Return the section under "## <version>", up to the next "#" or "##" heading outside a code fence."""
    lines = changelog.replace("\r\n", "\n").split("\n")
    inside = fenced(lines)
    for i, line in enumerate(lines):
        match = None if inside[i] else VERSION_HEADING.match(line)
        if match and match.group(1) == version:
            body = []
            for j in range(i + 1, len(lines)):
                if not inside[j] and SECTION_END.match(lines[j]):
                    break
                body.append(lines[j])
            return Section(match.group(2) or "", "\n".join(body).strip())
    return None


def summary(section: Section) -> str:
    """The text between the version's heading and its first subheading."""
    lines = []
    for line in section.body.split("\n"):
        if SUBHEADING.match(line):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def summary_problems(text: str, version: str) -> list[str]:
    if not text:
        return [f"The {version} section in CHANGELOG.md has no summary. Put a short plain-text paragraph under its "
                "heading, before \"### Before you update\". The Comfy Registry shows it as the version's changelog."]
    found = []
    if re.search(r"\n\s*\n", text):
        found.append(f"The {version} summary in CHANGELOG.md is more than one paragraph. The Comfy Registry runs "
                     "paragraphs together, so keep it to one.")
    markdown = MARKDOWN.search(text)
    if markdown:
        found.append(f"The {version} summary in CHANGELOG.md has Markdown in it ({markdown.group().strip()!r}). The "
                     "Comfy Registry shows it as plain text, so write names without bold, code font or links.")
    length = len(" ".join(text.split()))
    if length > SUMMARY_LIMIT:
        found.append(f"The {version} summary in CHANGELOG.md is {length} characters. Use at most {SUMMARY_LIMIT}. "
                     "The Comfy Registry's version list shows about two lines of it.")
    return found


def problems(section: Section | None, version: str) -> list[str]:
    """What keeps the section from being published as release notes; empty when it's fine."""
    if section is None:
        return [f"CHANGELOG.md has no section for {version}. Add one headed \"## {version}: <a few words>\"."]
    found = summary_problems(summary(section), version)
    # A heading inside a code fence is an example, not the section's own heading
    lines = section.body.split("\n")
    inside = fenced(lines)
    start = next((i + 1 for i, line in enumerate(lines) if not inside[i] and BEFORE_YOU_UPDATE.match(line)), None)
    if start is None:
        return [*found, f"The {version} section in CHANGELOG.md has no \"### Before you update\" heading."]
    under = []
    for i in range(start, len(lines)):
        if not inside[i] and SUBHEADING.match(lines[i]):
            break
        under.append(lines[i])
    if not "".join(under).strip():
        return [*found, f"\"### Before you update\" in the {version} section is empty. If there's nothing to do, say so."]
    return found


def fold_generated(generated: str) -> str:
    """GitHub's generated notes, with the PR list folded in a <details> block and the compare link after it."""
    lines = generated.replace("\r\n", "\n").strip().split("\n")
    compare = [line for line in lines if FULL_CHANGELOG.match(line)]
    rest = [line for line in lines if not FULL_CHANGELOG.match(line) and not GENERATED_HEADING.match(line)]
    listing = "\n".join(rest).strip()
    parts = []
    if listing:
        parts.append(f"<details>\n<summary>Pull requests in this release</summary>\n\n{listing}\n\n</details>")
    parts.extend(compare)
    return "\n\n".join(parts)


def release_notes(section: Section, generated: str) -> str:
    folded = fold_generated(generated)
    return f"{section.body}\n\n{folded}\n" if folded else f"{section.body}\n"


def release_title(section: Section, version: str) -> str:
    return f"v{version}: {section.title}" if section.title else f"v{version}"


def registry_changelog(section: Section, version: str, repo: str) -> str:
    """The summary on one line, as the registry shows it anyway, then a link to the full notes."""
    return f"{' '.join(summary(section).split())} Full notes: https://github.com/{repo}/releases/tag/v{version}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["check", "notes", "registry"])
    parser.add_argument("--version", help="defaults to the version in pyproject.toml")
    parser.add_argument("--changelog", type=Path, default=ROOT / "CHANGELOG.md")
    parser.add_argument("--generated", type=Path, help="notes: GitHub's generated release notes")
    parser.add_argument("--out", type=Path, help="notes, registry: write the notes or changelog here")
    parser.add_argument("--title-out", type=Path, help="notes: write the release title here")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"),
                        help="registry: OWNER/REPO for the release link; defaults to $GITHUB_REPOSITORY")
    args = parser.parse_args(argv)

    version = (args.version or project_version(ROOT / "pyproject.toml")).removeprefix("v")
    text = args.changelog.read_text(encoding="utf-8") if args.changelog.exists() else ""
    section = find_section(text, version)
    found = problems(section, version)
    for problem in found:
        print(f"::error file=CHANGELOG.md::{problem}")
    if found:
        return 1

    if args.command == "check":
        print(f"CHANGELOG.md has notes for {version}")
        return 0

    if args.command == "registry":
        if not (args.out and args.repo):
            parser.error("registry needs --out and --repo (or $GITHUB_REPOSITORY)")
        args.out.write_text(registry_changelog(section, version, args.repo), encoding="utf-8")
        print(f"Comfy Registry changelog for {version} taken from its CHANGELOG.md summary")
        return 0

    if not (args.generated and args.out and args.title_out):
        parser.error("notes needs --generated, --out and --title-out")
    args.out.write_text(release_notes(section, args.generated.read_text(encoding="utf-8")), encoding="utf-8")
    args.title_out.write_text(release_title(section, version), encoding="utf-8")
    print(f"Release notes for {version} taken from CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
