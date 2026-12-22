"""Work out which ComfyUI and frontend versions to test, and print them as a GitHub Actions matrix.

  --comfyui latest   the newest ComfyUI release tag (vX.Y.Z)
  --comfyui master   ComfyUI's master branch
  --comfyui v0.48.0  that tag
  --frontend both    two lanes: the frontend that ComfyUI version pins, and the newest frontend on PyPI
  --frontend pinned  only the pinned one
  --frontend latest  only the newest on PyPI
  --frontend 1.61.17 that version
  --oldest pyproject.toml   with latest and both, one more lane: the oldest ComfyUI that file's requires-comfyui allows,
                     with the frontend it pins, on the oldest Python the pack supports

Needs no token: tags come from git, the pin from ComfyUI's requirements.txt, the newest frontend from PyPI.
Every value is checked against a strict pattern before it reaches the matrix, because the workflow passes the matrix
to shell commands.
"""
import argparse
import json
import os
import re
import subprocess
import urllib.request

COMFY = "https://github.com/comfyanonymous/ComfyUI"
SEMVER = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
FRONTEND = re.compile(r"^\d+(\.\d+){1,3}$")  # a comfyui-frontend-package version, like 1.61.17
SHA = re.compile(r"^[0-9a-f]{10}$")
PYTHON, OLDEST_PYTHON = "3.12", "3.10"


def checked(value, pattern, what):
    if not pattern.fullmatch(value):
        raise SystemExit(f"not a valid {what}: {value!r}")
    return value


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "comfyui-compat-check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def latest_tag():
    out = subprocess.run(["git", "ls-remote", "--tags", "--refs", COMFY], check=True, capture_output=True, text=True).stdout
    tags = [line.split("refs/tags/")[1] for line in out.splitlines() if "refs/tags/" in line]
    tags = [t for t in tags if SEMVER.match(t)]
    return max(tags, key=lambda t: tuple(int(x) for x in SEMVER.match(t).groups()))


def commit_of(ref):
    out = subprocess.run(["git", "ls-remote", COMFY, ref], check=True, capture_output=True, text=True).stdout
    return checked(out.split()[0][:10], SHA, "commit") if out.strip() else ""


def pinned_frontend(ref):
    reqs = fetch(f"https://raw.githubusercontent.com/comfyanonymous/ComfyUI/{ref}/requirements.txt")
    m = re.search(r"^comfyui-frontend-package==([\w.]+)", reqs, re.M)
    if not m:
        raise SystemExit(f"could not find the frontend pin in ComfyUI {ref}'s requirements.txt")
    return checked(m.group(1), FRONTEND, "frontend version")


def oldest_tag(pyproject):
    with open(pyproject, encoding="utf-8") as f:
        m = re.search(r'^"?requires-comfyui"?\s*=\s*">=(\d+\.\d+\.\d+)"', f.read(), re.M)
    if not m:
        raise SystemExit(f'no requires-comfyui = ">=X.Y.Z" in {pyproject}')
    return checked(f"v{m.group(1)}", SEMVER, "ComfyUI version")


def newest_frontend():
    return checked(json.loads(fetch("https://pypi.org/pypi/comfyui-frontend-package/json"))["info"]["version"],
                   FRONTEND, "frontend version")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default="latest")
    ap.add_argument("--frontend", default="both")
    ap.add_argument("--oldest", metavar="PYPROJECT")
    a = ap.parse_args()
    ref = latest_tag() if a.comfyui in ("", "latest") else a.comfyui
    if ref != "master":
        checked(ref, SEMVER, "ComfyUI version (latest, master or a tag like v0.48.0)")
    if a.frontend not in ("both", "pinned", "latest", ""):
        checked(a.frontend, FRONTEND, "frontend (both, pinned, latest or a version like 1.61.17)")
    sha = commit_of(ref if ref == "master" else f"refs/tags/{ref}")
    label = f"master@{sha}" if ref == "master" else ref
    pinned = pinned_frontend(ref)
    lanes = []
    if a.frontend in ("both", "pinned", ""):
        lanes.append({"lane": "as-shipped", "comfyui": ref, "comfyui_label": label, "frontend": pinned})
    if a.frontend in ("both", "latest"):
        newest = newest_frontend()
        if a.frontend == "latest" or newest != pinned:
            lanes.append({"lane": "newest-frontend", "comfyui": ref, "comfyui_label": label, "frontend": newest})
    if a.frontend not in ("both", "pinned", "latest", ""):
        lanes.append({"lane": "chosen", "comfyui": ref, "comfyui_label": label, "frontend": a.frontend})
    if a.oldest and a.comfyui in ("", "latest") and a.frontend in ("", "both"):
        oldest = oldest_tag(a.oldest)
        if oldest != ref:
            lanes.append({"lane": "oldest", "comfyui": oldest, "comfyui_label": oldest,
                          "frontend": pinned_frontend(oldest), "python": OLDEST_PYTHON})
    for lane in lanes:
        lane.setdefault("python", PYTHON)
    summary = ", ".join(f"{l['lane']}: ComfyUI {l['comfyui_label']} with frontend {l['frontend']}" for l in lanes)
    print(summary)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"matrix={json.dumps({'include': lanes})}\n")
            f.write(f"summary={summary}\n")


if __name__ == "__main__":
    main()
