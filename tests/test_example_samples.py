"""The example workflows' footage reaches ComfyUI/input/ when an example opens: web/samples.js copies the files each
workflow lists under extra.filmcomp_samples, from the pack's example_workflows/media/. Example 09 mirrors MiniMax H3 Pro's
Example 12, and that pack copies its clip, so FilmComp's package leaves the clip out."""

import fnmatch
import json
from pathlib import Path

import av
import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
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


def test_examples_measure_the_users_footage_on_first_run():
    positions = {"FilmCompMatchFilmOptics": 1, "FilmCompGrainMatch": 0}
    seen = set()
    for path in WORKFLOWS:
        wf = load(path)
        for graph in [wf, *wf.get("definitions", {}).get("subgraphs", [])]:
            for node in graph["nodes"]:
                if node["type"] not in positions:
                    continue
                seen.add(node["type"])
                named, values = node["widgets_values_named"], node["widgets_values"]
                choice = values[positions[node["type"]]]
                assert named["auto_detect"] == choice, path.name
                # Example 09 comes from MiniMax H3 Pro. Its original toggle maps to Measure once.
                if path.name == SHARED and choice is True:
                    continue
                assert choice == "Automatic", path.name
                assert named["measurement_state"] == values[-1] == "", path.name
    assert seen == positions.keys()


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
    nodes = {n["id"]: n for n in wf["nodes"]}

    def fed(source):
        """The (node type, input name) pairs that a node's outputs reach, through KJNodes' Set and Get nodes."""
        for link in wf["links"]:
            if link[1] != source:
                continue
            target = nodes[link[3]]
            if target["type"] == "SetNode":
                for get in wf["nodes"]:
                    if get["type"] == "GetNode" and get["widgets_values"][0] == target["widgets_values"][0]:
                        yield from fed(get["id"])
            else:
                yield target["type"], target["inputs"][link[4]]["name"]

    for node in wf["nodes"]:
        if node["type"] != "LoadVideo" or (path.stem[:2], node["widgets_values"][0]) in FULL_SIZE:
            continue
        # MiniMax H3 Pro's example_video compares the file with its sample and decodes no batch of frames
        targets = {kind for kind, name in fed(node["id"]) if name != "example_video"}
        if path.stem[:2] == "13":
            assert targets == {"FilmCompFinishVideo"}  # reads bounded windows directly from the file
            continue
        assert targets == {"FilmCompWorkingResolution"}, f"{node['widgets_values'][0]} feeds {targets}"


def test_replace_a_person_leaves_room_for_the_loaded_photo():
    nodes = load(EXAMPLES / "05_replace_a_person.json")["nodes"]
    photo, = (node for node in nodes if node["type"] == "LoadImage")
    x, y = photo["pos"]
    width, height = photo["size"]
    # ComfyUI expands the loader to 325 units when the portrait appears. Titles extend 30 units above pos.
    bottom = y + max(height, 325)
    for node in nodes:
        left, top = node["pos"]
        if top > y and left < x + width and left + node["size"][0] > x:
            assert top - 30 >= bottom, f"Photo preview covers {node.get('title', node['type'])}"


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


def test_finish_shot_compares_a_range_and_writes_the_full_shot():
    wf = load(EXAMPLES / "11_finish_a_shot_in_one_node.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    assert {n["type"] for n in nodes.values()} == {
        "LoadVideo", "FilmCompWorkingResolution", "FilmCompFinishShot", "FilmCompCompareVideo",
        "FilmCompWriteVideo", "MarkdownNote",
    }
    by_type = {n["type"]: k for k, n in nodes.items()}
    finish = by_type["FilmCompFinishShot"]
    compare = by_type["FilmCompCompareVideo"]
    write = by_type["FilmCompWriteVideo"]
    for name, file in [("images", "convertible_h3_render.mp4"), ("reference", "convertible.mp4")]:
        working, slot = edges[finish, name]
        assert nodes[working]["type"] == "FilmCompWorkingResolution" and slot == 0
        loader, _ = edges[working, "video"]
        assert nodes[loader]["widgets_values"][0] == file
    raw, _ = edges[finish, "images"]
    assert edges[compare, "a"] == (raw, 0)
    assert edges[compare, "b"] == edges[write, "images"] == (finish, 0)
    assert edges[compare, "fps"] == edges[write, "fps"] == (raw, 2)
    values = nodes[compare]["widgets_values_named"]
    assert [values["start_frame"], values["frame_count"]] == nodes[compare]["widgets_values"][1:3] == [50, 12]


def test_check_shot_compares_both_reports_to_the_same_film():
    wf = load(EXAMPLES / "12_check_a_shot_before_and_after_finishing.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    assert {n["type"] for n in nodes.values()} == {
        "LoadVideo", "FilmCompWorkingResolution", "FilmCompCheckShot", "FilmCompFinishShot",
        "FilmCompCompareVideo", "MarkdownNote",
    }
    compare = next(n for n in nodes.values() if n["type"] == "FilmCompCompareVideo")
    before, after = (edges[compare["id"], side][0] for side in ("a", "b"))
    assert nodes[before]["type"] == nodes[after]["type"] == "FilmCompCheckShot"
    finish, output = edges[after, "images"]
    assert nodes[finish]["type"] == "FilmCompFinishShot" and output == 0
    assert edges[before, "images"] == edges[finish, "images"]
    assert edges[before, "reference"] == edges[after, "reference"] == edges[finish, "reference"]
    for slot, clip in [("images", "convertible_h3_render.mp4"), ("reference", "convertible.mp4")]:
        working, _ = edges[finish, slot]
        loader, _ = edges[working, "video"]
        assert nodes[loader]["widgets_values"][0] == clip
    assert edges[compare["id"], "fps"] == (edges[finish, "images"][0], 2)
    values = compare["widgets_values_named"]
    assert [values["start_frame"], values["frame_count"]] == compare["widgets_values"][1:3] == [50, 12]


def test_chunked_example_streams_both_files_and_exports_the_whole_render():
    wf = load(EXAMPLES / "13_finish_a_video_in_chunks.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    assert {n["type"] for n in nodes.values()} == {"LoadVideo", "FilmCompFinishVideo", "MarkdownNote"}
    finish = next(n for n in nodes.values() if n["type"] == "FilmCompFinishVideo")
    sources = {finish["inputs"][slot]["name"]: nodes[src]["widgets_values"][0]
               for _, src, _, dst, slot, _ in wf["links"] if dst == finish["id"]}
    assert sources == {"video": "convertible_h3_render.mp4", "reference": "convertible.mp4"}
    values = finish["widgets_values_named"]
    assert list(values.values()) == finish["widgets_values"]
    assert values["chunk_size"] == 8 and values["start_frame"] == values["frame_count"] == 0
    assert values["review_copy"] and values["include_audio"]


def test_inspection_example_checks_coverage_without_exporting():
    wf = load(EXAMPLES / "14_inspect_a_repair.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    by_type = {n["type"]: k for k, n in nodes.items()}
    assert set(by_type) == {"LoadVideo", "FilmCompWorkingResolution", "LoadImage", "ImageToMask",
                            "FilmCompReplacementComposite", "GrowMask", "FilmCompInspectRepair", "MarkdownNote"}
    inspector, composite = by_type["FilmCompInspectRepair"], by_type["FilmCompReplacementComposite"]
    grow = by_type["GrowMask"]
    assert edges[inspector, "original"] == edges[composite, "original"]
    assert edges[inspector, "repaired"] == (composite, 0)
    assert edges[inspector, "mask"] == edges[grow, "mask"] == (composite, 1)
    assert edges[inspector, "coverage"] == (grow, 0)
    assert nodes[grow]["widgets_values_named"]["expand"] == -8
    for n in nodes.values():
        if n["type"] == "FilmCompWorkingResolution":
            assert n["widgets_values_named"]["frame_count"] == 24


def test_grain_preset_comparison_only_changes_the_stock():
    wf = load(EXAMPLES / "15_compare_grain_presets.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    assert {n["type"] for n in nodes.values()} == {
        "LoadVideo", "FilmCompWorkingResolution", "FilmCompFilmGrain", "FilmCompCompareVideo", "MarkdownNote",
    }
    compare = next(n for n in wf["nodes"] if n["type"] == "FilmCompCompareVideo")
    a, b = (edges[compare["id"], side][0] for side in ("a", "b"))
    assert nodes[a]["type"] == nodes[b]["type"] == "FilmCompFilmGrain"
    assert edges[a, "images"] == edges[b, "images"]
    source, _ = edges[a, "images"]
    assert nodes[source]["type"] == "FilmCompWorkingResolution"
    assert nodes[source]["widgets_values"][-2:] == [50, 12]
    assert edges[compare["id"], "fps"] == (source, 2)
    assert compare["widgets_values"][1:] == [0, 0, 0]
    assert [nodes[k]["widgets_values"][0] for k in (a, b)] == ["65 mm color, fine grain", "Super 8 color, home movie"]
    assert nodes[a]["widgets_values"][1:] == nodes[b]["widgets_values"][1:] == [
        "from stock", 1, 1, 1, 1, 1, 0, "fixed",
    ]


def test_saved_masks_cover_both_paris_clips():
    path = str(MEDIA / "paris_carriage_masks.webp")
    count = cv2.imcount(path)
    first = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    height, width = first.shape[:2]
    # A flattened still or a grayscale conversion would repeat one mask across frames or subjects.
    assert count > 1
    blue, green, red = cv2.split(first)[:3]
    for a, b in ((blue, green), (green, red), (red, blue)):
        assert a.min() == 0 and a.max() == 255 and (a != b).any()
    for clip in ("paris_carriage.mp4", "paris_carriage_render.mp4"):
        with av.open(str(MEDIA / clip)) as container:
            video = container.streams.video[0]
            assert (video.frames, video.codec_context.height, video.codec_context.width) == (count, height, width)


def test_saved_masks_composite_needs_no_model():
    wf = load(EXAMPLES / "08b_composite_with_saved_masks.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    assert {n["type"] for n in nodes.values() if not n["type"].startswith("FilmComp")} == {
        "LoadVideo", "LoadImage", "ImageToMask", "GrowMask", "MarkdownNote",
    }

    def node(kind):
        return next(k for k, n in nodes.items() if n["type"] == kind)

    composite = node("FilmCompReplacementComposite")
    masks = node("LoadImage")
    assert nodes[masks]["widgets_values"][0] == "paris_carriage_masks.webp"
    for socket, channel in (("original_mask", "red"), ("generated_mask", "green"), ("exclude_mask", "blue")):
        split, output = edges[composite, socket]
        assert nodes[split]["type"] == "ImageToMask" and output == 0
        assert nodes[split]["widgets_values_named"]["channel"] == nodes[split]["widgets_values"][0] == channel
        assert edges[split, "image"] == (masks, 0)

    motion, grain = node("FilmCompMatchMotionBlur"), node("FilmCompGrainMatch")
    compare, write, grow = node("FilmCompCompareVideo"), node("FilmCompWriteVideo"), node("GrowMask")
    film, _ = edges[composite, "original"]
    render, _ = edges[composite, "generated"]
    assert nodes[edges[film, "video"][0]]["widgets_values"][0] == "paris_carriage.mp4"
    assert nodes[edges[render, "video"][0]]["widgets_values"][0] == "paris_carriage_render.mp4"
    assert edges[motion, "images"] == (composite, 0)
    assert edges[grain, "render"] == (motion, 0)
    assert edges[compare, "a"] == edges[grain, "film"] == (film, 0)
    assert edges[compare, "b"] == edges[write, "images"] == (grain, 0)
    for port in ((compare, "mask"), (motion, "mask"), (grain, "region"), (grow, "mask")):
        assert edges[port] == (composite, 1)
    assert edges[compare, "fps"] == edges[write, "fps"] == (film, 2)
    assert edges[write, "source"] == (film, 3)
    assert edges[write, "coverage"] == (grow, 0)


def test_shadow_masks_cover_the_plate_and_the_render():
    path = str(MEDIA / "white_sands_walk_masks.webp")
    count = cv2.imcount(path)
    first = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    height, width = first.shape[:2]
    ground, shadow, figure = cv2.split(first)[:3]
    assert count > 1
    for a, b in ((ground, shadow), (shadow, figure), (figure, ground)):  # not one mask read twice
        assert a.min() == 0 and a.max() == 255 and (a != b).any()
    assert (ground > 0).mean() < 0.1  # the rest of the sand stays the film's
    for clip in ("white_sands_plate.mp4", "white_sands_astronaut_render.mp4"):
        with av.open(str(MEDIA / clip)) as container:
            video = container.streams.video[0]
            assert (video.frames, video.codec_context.height, video.codec_context.width) == (count, height, width)


def test_shadow_transfer_brings_the_shadow_and_footprints_but_not_the_desert():
    wf = load(EXAMPLES / "16_transfer_a_cast_shadow.json")
    nodes = {n["id"]: n for n in wf["nodes"]}
    edges = {(dst, nodes[dst]["inputs"][i]["name"]): (src, out) for _, src, out, dst, i, _ in wf["links"]}
    assert {n["type"] for n in nodes.values() if not n["type"].startswith("FilmComp")} == {
        "LoadVideo", "LoadImage", "ImageToMask", "MaskComposite", "GrowMask", "MarkdownNote",
    }

    def node(kind):
        return next(k for k, n in nodes.items() if n["type"] == kind)

    def clip(port):
        working, slot = edges[port]
        assert nodes[working]["type"] == "FilmCompWorkingResolution" and slot == 0
        return nodes[edges[working, "video"][0]]["widgets_values"][0]

    def channel(port):
        split, _ = edges[port]
        assert nodes[split]["type"] == "ImageToMask"
        return nodes[split]["widgets_values_named"]["channel"]

    extract, shadow = node("FilmCompShadowExtract"), node("FilmCompShadowComposite")
    compare, write = node("FilmCompCompareVideo"), node("FilmCompWriteVideo")
    figure, _ = edges[write, "images"]
    ground, _ = edges[figure, "original"]
    assert nodes[figure]["type"] == nodes[ground]["type"] == "FilmCompReplacementComposite"
    assert clip((extract, "render")) == clip((figure, "generated")) == clip((compare, "a")) == "white_sands_astronaut_render.mp4"
    assert clip((shadow, "original")) == "white_sands_plate.mp4"
    assert channel((extract, "shadow_mask")) == "green"
    assert channel((extract, "exclude_mask")) == "red"  # white boots would count as sunlit ground
    assert edges[shadow, "density"] == (extract, 0)
    assert nodes[shadow]["widgets_values_named"]["tint"] == 1  # the real shadow in this clip is blue
    # The footprints and dust come from the render, without its figure or its own darker shadow.
    assert edges[ground, "original"] == (shadow, 0)
    assert clip((ground, "generated")) == "white_sands_astronaut_render.mp4"
    assert channel((ground, "original_mask")) == "blue"
    grown, _ = edges[ground, "exclude_mask"]
    both, _ = edges[grown, "mask"]
    assert nodes[both]["widgets_values_named"]["operation"] == "add"
    assert {channel((both, "destination")), channel((both, "source"))} == {"red", "green"}
    # The finished ground is also the clean plate, or the render's sand would show around the figure.
    assert edges[figure, "original"] == edges[figure, "clean_plate"] == (ground, 0)
    assert channel((figure, "original_mask")) == channel((figure, "generated_mask")) == "red"
    assert edges[compare, "b"] == edges[write, "images"] == (figure, 0)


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
        rel = (MEDIA / f).relative_to(ROOT).as_posix()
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
    ("example_workflows/media/dancer_1949.mp4", True),
    ("example_workflows/media/traffic.mp4", False),
    ("example_workflows/01_remove_traffic_from_a_film_shot.json", False),
    ("tests/test_example_samples.py", True),
    ("requirements-dev.txt", True),
    ("requirements.txt", False),
    ("web/samples.js", False),
])
def test_comfyignore_matching(rel, ignored):
    assert comfyignored(rel) == ignored
