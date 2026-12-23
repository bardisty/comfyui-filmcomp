"""Decide what release.yml has to do for the version in pyproject.toml, and write it to GITHUB_OUTPUT.

  version      the version in pyproject.toml
  publish      send it to the Comfy Registry, because it isn't there yet
  check        run CI on this commit first, because something will be released (or this is a dry run)
  skip_compat  leave the ComfyUI tests out of that CI run

A push that only edits CHANGELOG.md or the metadata of a released version gets false for all three, and release.yml
just updates the notes. A failed lookup stops the release instead of guessing: the Registry refuses a second upload of
the same version, and an immutable GitHub release can't be taken back.
"""
import os
import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


def read_project(text):
    """name and version, without tomllib, so the tests can import this on Python 3.10"""
    table = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    found = dict(re.findall(r"^(name|version)\s*=\s*\"([^\"]+)\"", table.group(1) if table else "", re.M))
    if set(found) != {"name", "version"}:
        raise SystemExit("pyproject.toml needs a name and a version under [project]")
    return found["name"], found["version"]


def published(name, version):
    # Asking for the one version also finds it while the Registry is still reviewing it.
    url = f"https://api.comfy.org/nodes/{quote(name, safe='')}/versions/{quote(version, safe='')}"
    try:
        with urlopen(Request(url, headers={"User-Agent": "comfyui-node-release"}), timeout=30):
            return True
    except HTTPError as error:
        if error.code != 404:
            raise
        return False


def tagged(version):
    return bool(subprocess.check_output(["git", "tag", "--list", f"v{version}"], text=True).strip())


def plan(mode, on_registry, on_github):
    dry = mode.startswith("dry run")
    return {
        "publish": not dry and not on_registry,
        "check": dry or not (on_registry and on_github),
        "skip_compat": mode == "release without the ComfyUI tests",
    }


def main():
    name, version = read_project(Path("pyproject.toml").read_text(encoding="utf-8"))
    mode = os.environ.get("MODE") or "release"
    on_registry, on_github = published(name, version), tagged(version)
    decided = plan(mode, on_registry, on_github)
    print(f"{name} {version}: on the Registry: {on_registry}, tagged on GitHub: {on_github}, mode: {mode}\n{decided}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"version={version}", file=out)
        for key, value in decided.items():
            print(f"{key}={str(value).lower()}", file=out)


if __name__ == "__main__":
    main()
