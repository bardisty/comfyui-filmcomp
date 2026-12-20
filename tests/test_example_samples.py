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
    # Keep full-size 4K batches out of the repair workflows.
    wf = load(path)
    types = {n["id"]: n["type"] for n in wf["nodes"]}
    for node in wf["nodes"]:
        if node["type"] != "LoadVideo" or (path.stem[:2], node["widgets_values"][0]) in FULL_SIZE:
            continue
        targets = {types[link[3]] for link in wf["links"] if link[1] == node["id"]}
        assert targets == {"FilmCompWorkingResolution"}, f"{node['widgets_values'][0]} feeds {targets}"


def test_film_profile_compares_the_sharper_part_of_the_render():
    wf = load(EXAMPLES / "10_reuse_a_film_profile.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    compare = next(n for n in wf["nodes"] if n["type"] == "FilmCompCompareVideo")
    raw, slot = edges[compare["id"], "a"]
    applied, output = edges[compare["id"], "b"]
    # Trimming before applying the profile changes its measurements and resets the viewer's frame numbers.
    assert nodes[raw]["type"] == "FilmCompWorkingResolution" and slot == 0
    loader, _ = edges[raw, "video"]
    assert nodes[loader]["widgets_values"][0] == "convertible_h3_render.mp4"
    assert nodes[applied]["type"] == "FilmCompApplyFilmProfile" and output == 0
    assert edges[applied, "images"] == (raw, slot)
    values = compare["widgets_values_named"]
    assert [values["start_frame"], values["frame_count"]] == compare["widgets_values"][1:3] == [50, 12]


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


@pytest.mark.parametrize("workflow", [
    "04_remove_a_person_and_their_cast_shadow.json",
    "04b_remove_a_person_and_their_cast_shadow_with_void.json",
])
def test_shadow_removal_fills_clean_plate_gaps(workflow):
    wf = load(EXAMPLES / workflow)
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}

    def node(kind):
        return next(k for k, n in nodes.items() if n["type"] == kind)

    plate = node("FilmCompTemporalCleanPlate")
    inverse = node("InvertMask")
    gaps = node("ThresholdMask")
    paste = node("ImageCompositeMasked")
    present = node("FilmCompMaskPresent")
    write = node("FilmCompWriteVideo")
    switch, output = edges[write, "images"]
    assert nodes[switch]["type"] == "ComfySwitchNode" and output == 0
    # The sample is already stabilized. Keep the source framing through delivery.
    assert nodes[plate]["widgets_values_named"]["camera"] == "locked off"
    assert edges[plate, "original"] == (node("FilmCompWorkingResolution"), 0)
    assert (write, "track") not in edges
    # Both tracks must be excluded from the frames that donate background to the plate.
    removal, _ = edges[plate, "remove_mask"]
    assert nodes[removal]["type"] == "MaskComposite"
    assert nodes[removal]["widgets_values_named"]["operation"] == "add"
    for socket, subject in (("destination", "person"), ("source", "shadow")):
        mask, _ = edges[removal, socket]
        track, _ = edges[mask, "track_data"]
        prompt, _ = edges[track, "conditioning"]
        assert nodes[prompt]["widgets_values_named"]["text"] == subject
        assert nodes[track]["widgets_values_named"]["max_objects"] == 1
    assert edges[inverse, "mask"] == (plate, 1)  # valid includes the untouched background
    assert edges[gaps, "mask"] == (inverse, 0)
    assert edges[present, "mask"] == (gaps, 0)
    assert edges[paste, "destination"] == edges[switch, "on_false"] == (plate, 0)
    assert nodes[paste]["widgets_values_named"]["resize_source"] is True
    assert edges[switch, "switch"] == (present, 0)
    assert edges[switch, "on_true"] == (paste, 0)
    # Missing a pass here would bring the original subject back on a source-size export.
    coverage, _ = edges[write, "coverage"]
    assert nodes[coverage]["type"] == "MaskComposite"
    assert nodes[coverage]["widgets_values_named"]["operation"] == "add"
    fill = edges[paste, "mask"]
    assert {edges[coverage, "source"], edges[coverage, "destination"]} == {(plate, 2), fill}

    if workflow.startswith("04_"):
        paint = node("ProPainterInpaint")
        assert edges[paint, "mask"] == fill == (gaps, 0)
        assert edges[paint, "image"] == (plate, 0)
        assert edges[paste, "source"] == (paint, 0)
        return

    # VOID runs without another node pack. Its outer feather must never uncover the original gaps.
    assert all(n["properties"]["cnr_id"] in {"filmcomp", "comfy-core"}
               for n in nodes.values() if n["type"] != "MarkdownNote")
    feather, _ = fill
    assert nodes[feather]["type"] == "MaskComposite"
    assert nodes[feather]["widgets_values_named"]["operation"] == "add"
    assert edges[feather, "destination"] == (gaps, 0)
    join = node("JoinImageWithAlpha")
    assert edges[join, "image"] == (plate, 0)
    assert edges[join, "alpha"] == (gaps, 0)
    split = node("SplitImageWithAlpha")
    condition = node("VOIDInpaintConditioning")
    assert edges[condition, "video"] == (split, 0)
    assert edges[condition, "quadmask"] == (split, 1)

    # Append copies of the last frame and its mask together. VOID takes the next 8n + 5 frames.
    scale = node("ImageScale")
    size = node("GetImageSize")
    batch = node("BatchImagesNode")
    repeat = node("RepeatImageBatch")
    last, _ = edges[repeat, "image"]
    assert edges[scale, "image"] == (join, 0)
    assert edges[size, "image"] == edges[last, "image"] == edges[batch, "images.image0"] == (scale, 0)
    assert nodes[last]["widgets_values_named"] == {"batch_index": -1, "length": 1}
    assert nodes[repeat]["widgets_values_named"]["amount"] == 7
    assert edges[batch, "images.image1"] == (repeat, 0)
    assert edges[split, "image"] == (batch, 0)

    # Trim the selected pass to the unpadded frame count before compositing onto the plate.
    trim, _ = edges[paste, "source"]
    assert nodes[trim]["type"] == "ImageFromBatch"
    padded = node("ComfyMathExpression")
    assert nodes[padded]["widgets_values_named"]["expression"] == "a + (5 - a) % 8"
    assert edges[padded, "values.a"] == edges[trim, "length"] == (size, 2)
    assert edges[condition, "length"] == edges[node("VOIDWarpedNoise"), "length"] == (padded, 1)
    refine, _ = edges[trim, "image"]
    assert nodes[refine]["type"] == "ComfySwitchNode"
    assert nodes[refine]["widgets_values_named"]["switch"] is False
    assert edges[refine, "on_false"] == edges[node("VOIDWarpedNoise"), "video"]
    assert edges[refine, "on_true"] != edges[refine, "on_false"]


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
