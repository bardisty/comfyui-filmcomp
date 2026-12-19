"""The example workflows' footage reaches ComfyUI/input/ when an example opens: web/samples.js copies the files each
workflow lists under extra.filmcomp_samples, from the pack's examples/media/. Example 09 mirrors MiniMax H3 Pro's
Example 12, and that pack copies its clip, so FilmComp's package leaves the clip out."""

import fnmatch
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MEDIA = EXAMPLES / "media"
KEY = "filmcomp_samples"
LOADERS = {"LoadVideo": "file", "LoadImage": "image"}  # the widget that names the file
SHARED = "09_advanced_character_replacement_with_minimax_h3.json"
MB = 1_000_000
MAX_FILE = 8 * MB  # every Manager install and update downloads the footage
MAX_TOTAL = 35 * MB

WORKFLOWS = sorted(EXAMPLES.glob("*.json"))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def loaders(wf):
    return [n for n in wf["nodes"] if n["type"] in LOADERS]


def comfyignored(rel):
    """Whether .comfyignore leaves `rel` (a repo path with forward slashes) out of the registry package, for the
    gitignore patterns the file uses: a name matches at any depth, a path with a slash matches from the repo root, and
    a trailing slash matches a folder and everything in it."""
    parts = rel.split("/")
    for line in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines():
        pat = line.strip()
        if not pat or pat.startswith("#"):
            continue
        folder = pat.endswith("/")
        pat = pat.strip("/")
        if "/" in pat:
            depth = pat.count("/") + 1
            if fnmatch.fnmatchcase("/".join(parts[:depth]), pat) and (len(parts) > depth or not folder):
                return True
        elif any(fnmatch.fnmatchcase(p, pat) for p in (parts[:-1] if folder else parts)):
            return True
    return False


def listed_files():
    return {s["file"].removeprefix("media/") for wf in WORKFLOWS for s in load(wf).get("extra", {}).get(KEY, [])}


@pytest.mark.parametrize("path", [w for w in WORKFLOWS if w.name != SHARED], ids=lambda p: p.stem[:2])
def test_every_loader_lists_its_file(path):
    wf = load(path)
    listed = {s["nodeId"]: s for s in wf.get("extra", {}).get(KEY, [])}
    found = loaders(wf)
    assert found, "no Load Video or Load Image node"
    for node in found:
        entry = listed.pop(node["id"], None)
        assert entry, f"{node['type']} #{node['id']} has no {KEY} entry"
        assert entry == {"nodeId": node["id"], "widget": LOADERS[node["type"]], "file": "media/" + node["widgets_values"][0]}
        assert (MEDIA / node["widgets_values"][0]).is_file()
    assert not listed, f"{KEY} lists nodes that aren't loaders: {sorted(listed)}"
    # the hook only sees the top-level graph
    for sub in (wf.get("definitions") or {}).get("subgraphs", []):
        assert not loaders(sub), f"a loader inside subgraph {sub.get('name')} can't get its file copied"


# A generated shot that is itself the deliverable: Working Resolution would shrink what the example writes
FULL_SIZE = {("03", "convertible_h3_render.mp4"), ("07", "convertible_h3_render.mp4")}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem[:2])
def test_footage_goes_through_working_resolution(path):
    # A user's 4K clip at full size takes about 50 GB of RAM in Example 04
    wf = load(path)
    types = {n["id"]: n["type"] for n in wf["nodes"]}
    for node in wf["nodes"]:
        if node["type"] != "LoadVideo" or (path.stem[:2], node["widgets_values"][0]) in FULL_SIZE:
            continue
        targets = {types[link[3]] for link in wf["links"] if link[1] == node["id"]}
        assert targets == {"FilmCompWorkingResolution"}, f"{node['widgets_values'][0]} feeds {targets}"


# The examples that keep the original film around what they change
KEEPS_FILM = ("01", "04", "05", "06", "08")


@pytest.mark.parametrize("path", [w for w in WORKFLOWS if w.stem[:2] in KEEPS_FILM], ids=lambda p: p.stem[:2])
def test_repaired_film_is_written_at_its_own_size(path):
    wf = load(path)
    write = next(n for n in wf["nodes"] if n["type"] == "FilmCompWriteVideo")
    wired = {i["name"] for i in write["inputs"] if i.get("link")}
    assert {"source", "coverage"} <= wired
    working = [n["widgets_values"] for n in wf["nodes"] if n["type"] == "FilmCompWorkingResolution"]
    assert any(values[2] for values in working), "deliver_at_source_resolution is off"


def test_shared_example_is_left_to_minimax_h3_pro():
    # The sync from MiniMax H3 Pro overwrites 09, and FilmComp's package doesn't ship its clip.
    assert KEY not in load(EXAMPLES / SHARED).get("extra", {})


def test_the_package_ships_exactly_the_listed_footage():
    listed = listed_files()
    shared = {n["widgets_values"][0] for n in loaders(load(EXAMPLES / SHARED))}
    for f in sorted(p.name for p in MEDIA.iterdir()):
        rel = "examples/media/" + f
        if f in listed:
            assert not comfyignored(rel), f"{rel} is copied by an example but .comfyignore leaves it out of the package"
        elif f in shared:
            assert comfyignored(rel), f"{rel} is only for Example 09, which MiniMax H3 Pro supplies: add it to .comfyignore"
        else:
            pytest.fail(f"{rel} isn't used by any example")


def test_the_footage_stays_small():
    sizes = {f: (MEDIA / f).stat().st_size for f in listed_files()}
    big = {f: s for f, s in sizes.items() if s > MAX_FILE}
    assert not big, f"over {MAX_FILE // MB} MB: {big}"
    assert sum(sizes.values()) <= MAX_TOTAL, f"{sum(sizes.values()) / MB:.1f} MB of footage, over {MAX_TOTAL // MB} MB"


@pytest.mark.parametrize("rel, ignored", [
    ("docs/images/a.png", True),
    ("examples/media/dancer_1949.mp4", True),
    ("examples/media/traffic.mp4", False),
    ("examples/01_remove_traffic_from_a_film_shot.json", False),
    ("tests/test_example_samples.py", True),
    ("requirements-dev.txt", True),
    ("requirements.txt", False),
    ("web/samples.js", False),
])
def test_comfyignore_matching(rel, ignored):
    assert comfyignored(rel) == ignored
