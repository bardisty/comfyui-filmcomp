"""A node that did nothing, or less than asked, says so. Normal runs give a report without a warning."""

import json

import numpy as np
import pytest
import torch

from filmcomp import camera, composite, crop, detail, grain, ops, plate, proxy, shadow, write

N, H, W = 6, 96, 160


@pytest.fixture(autouse=True)
def comfy(monkeypatch):
    monkeypatch.setattr(ops.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(ops.comfy.utils, "common_upscale", lambda x, w, h, *_: torch.nn.functional.interpolate(
        x, size=(h, w), mode="bilinear"))
    monkeypatch.setattr(ops.io, "NodeOutput", lambda *args, ui=None, **kwargs: (*args, ui))
    monkeypatch.setattr(crop.ui, "PreviewText", lambda text: text)


def mask(x0=60, y0=30, x1=100, y1=70, n=N, h=H, w=W):
    m = torch.zeros(n, h, w)
    m[:, y0:y1, x0:x1] = 1
    return m


def frames(n=N, h=H, w=W):
    y, x = np.mgrid[0:h, 0:w]
    f = np.stack([0.4 + 0.2 * np.sin(x / 9), 0.4 + 0.2 * np.sin(y / 7), 0.4 + 0.1 * np.sin((x + y) / 5)], -1)
    return torch.from_numpy(f.astype(np.float32))[None].repeat(n, 1, 1, 1)


FILM, PERSON, EMPTY = frames(), mask(), torch.zeros(N, H, W)


# ---- masks longer than the shot

def test_longer_masks_share_one_line():
    a, b = torch.zeros(60, 4, 4), torch.zeros(70, 4, 4)
    assert ops._longer(12, mask=None, other=a[:12], still=a[:1]) == []
    assert ops._longer(12, original_mask=a) == ["The shot has 12 frames and original_mask 60, so its first 12 are used."]
    assert ops._longer(1, mask=a) == ["The shot has 1 frame and mask 60, so its first one is used."]
    assert ops._longer(12, x=a, y=b, z=a, w=a) == ["The shot has 12 frames and x, z and w 60, so their first 12 are used.",
                                                   "The shot has 12 frames and y 70, so its first 12 are used."]


def test_nodes_mention_a_longer_mask():
    long = mask(n=N + 4)
    line = "The shot has 6 frames and %s 10, so its first 6 are used."
    track = camera.TrackCamera.execute(FILM, camera.MODELS[2], 0, 0, exclude=long)
    assert line % "exclude" in track[1]
    still = dict(model=camera.MODELS[2], reference=0, width=W, height=H, matrices=[np.eye(3).tolist()] * N)
    assert line % "mask" in camera.Stabilize.execute(FILM, still, camera.Stabilize.MASK_MODES[0], True, mask=long)[-1]
    assert line % "mask" in crop.PersonCrop.execute(FILM, "full person", 0.2, 256, mask=long)[-1]
    assert line % "props_mask" in crop.InpaintCrop.execute(FILM, PERSON, 0, "full person", 0.2, 256, True,
                                                           props_mask=long)[-1]
    assert line % "mask" in crop.FixedBoxCrop.execute(FILM, 0, 0, 64, 64, 64, 64, mask=long)[-1]
    assert line % "remove_mask" in plate.TemporalCleanPlate.execute(FILM, long, 2, 1)[-1]
    assert line % "exclude" in plate.CleanStaticArea.execute(FILM, PERSON[:1], 0, 1, 0, 0, 50, exclude=long)[-1]
    assert line % "shadow_mask" in shadow.ShadowExtract.execute(FILM, long, 8, 1.5)[-1]
    assert line % "density" in shadow.ShadowComposite.execute(FILM, long * 0.5, 1.0, 1.5)[-1]


def test_working_resolution_names_the_cut_for_separate_masks(tmp_path, monkeypatch):
    clip = str(tmp_path / "clip.mov")
    write._write(clip, FILM, "24/1", next(iter(write.FORMATS)))
    monkeypatch.setattr(proxy, "_video_path", lambda *_: clip)
    monkeypatch.setattr(proxy.ui, "PreviewText", lambda text: text)
    run = lambda *span: proxy.WorkingResolution.execute(None, "source", True, True, *span)[-1]
    assert "Get Image from Batch, batch_index 2 and length 3." in run(2, 3)
    assert "Get Image from Batch" not in run(0, 3)


# ---- Replacement Composite

def replace(render=FILM, person=PERSON, new=PERSON, **kwargs):
    given = dict(grow=2, feather=2, search_radius=16, temporal_radius=0, color_match=False, grain=0, generated_mask=new)
    return composite.ReplacementComposite.execute(FILM, render, person, **{**given, **kwargs})[-1]


def test_replacement_composite_reports_nothing_unusual():
    assert "WARNING" not in replace()
    assert "WARNING" not in replace(render=frames(h=48, w=81))      # a model size, 1% off
    person, new = PERSON.clone(), PERSON.clone()
    person[4:], new[4:] = 0, 0                                     # both leave the picture
    person[4, 30:70, 97:100] = 1                                   # the original a frame later, almost gone
    assert "WARNING" not in replace(person=person, new=new)


def test_replacement_composite_reports_what_is_missing():
    assert replace(person=EMPTY).startswith("WARNING: original_mask is empty")
    assert "original_mask is empty" not in replace(person=EMPTY, new=None, matte="full frame")
    new = PERSON.clone()
    new[2:4] = 0
    assert "WARNING: generated_mask shows no one near the original person on 2 of 6 frames (2-3)" in replace(new=new)
    far = mask(0, 0, 20, 20)
    assert "on 6 of 6 frames (0-5)" in replace(new=far)
    assert "generated_mask" not in replace(new=new, matte="whole shot")
    assert "generated is 96x96 and original 160x96, so the render was stretched by 67%" in replace(render=frames(w=96))


# ---- crops

def test_a_stretched_crop_is_reported():
    run = lambda *box: crop.FixedBoxCrop.execute(FILM, *box)[-1]
    assert "WARNING" not in run(0, 0, 64, 64, 512, 512)
    assert "WARNING" not in run(0, 0, 100, 56, 1344, 768)          # 2% off, from rounding to 32 px
    report = run(0, 0, 160, 64, 512, 512)
    assert "The 160x64 box is scaled 3.20x across and 8.00x down to the 512x512 canvas." in report
    w, h = map(int, report.split("with a ")[1].split(" canvas")[0].split("x"))
    assert "WARNING" not in run(0, 0, 160, 64, w, h)               # the suggested canvas fits
    assert "cut to 60x64" in run(100, 0, 64, 64, 512, 512)


def test_a_followed_box_at_the_edge_can_be_stretched():
    thin = mask(0, 40, 160, 46)
    report = crop.PersonCrop.execute(FILM, "full person", 0.0, 256, mask=thin)[-1]
    assert "WARNING: the crop is stretched" in report and "Try a smaller margin or another short_edge." in report
    assert "stretched" not in crop.PersonCrop.execute(FILM, "full person", 0.2, 256, mask=PERSON)[-1]


def box(xy, grid=(17, 5)):
    return json.dumps(dict(w=32, h=32, xy=xy, W=W, H=H, grid=grid))


def test_paste_crop_reports_dropped_frames():
    run = lambda count, crops, grid=(17, 5): crop.PasteCrop.execute(
        frames(count), torch.zeros(crops, 32, 32, 3), box([[0, 0]] * N, grid))[-1]
    assert run(N, N) == "6 frames, a 32x32 box pasted into 160x96"
    assert "WARNING" not in run(N, 22)                             # 6 frames are padded to 22 for H3
    assert "WARNING: the crop has 23 frames, but the box covers 6, or 22 with its padding." in run(N, 23)
    assert "WARNING: the crop has 7 frames, but the box covers 6. " in run(N, 7, (1, 1))
    assert "WARNING: frames has 9 frames and the box covers 6, so the output ends after frame 5." in run(9, N)


def test_paste_crop_names_frame_grid_when_the_model_made_fewer_frames():
    with pytest.raises(ValueError, match=r"has 37 frames but the box covers 38.*frame_grid.*MiniMax H3 \(17k\+5\)"):
        crop.PasteCrop.execute(frames(38, 32, 32), torch.zeros(37, 32, 32, 3),
                               json.dumps(dict(w=32, h=32, xy=[[0, 0]] * 38)))


def test_crop_with_box_reports_frames_outside_the_box():
    moving = box([[t, 0] for t in range(N)])
    run = lambda count, b, index=0: crop.CropWithBox.execute(frames(count), b, index, 32, 32)[-1]
    assert run(1, moving, 5) == "1 image, cropped to 32x32 with the box of frame 5"
    assert "WARNING: index is 6, but the box ends at frame 5" in run(1, moving, 6)
    assert "WARNING" not in run(1, box([[4, 4]] * N), 99)          # a box that holds still is the same everywhere
    assert run(N, moving) == "6 frames, cropped to 32x32, 16 padded"
    assert "WARNING: images has 8 frames and the box covers 6" in run(8, moving)


# ---- Detail Composite, shadows and plates

def test_detail_composite_reports_when_nothing_was_blended():
    run = lambda m, **kw: detail.DetailComposite.execute(FILM, FILM.flip(2), m, 0.85, 1.6, 2, 0.0, 0.0, **kw)[-1]
    assert "WARNING" not in run(PERSON) and "detail reaches" in run(PERSON)
    assert run(EMPTY).startswith("WARNING: mask is empty")
    assert run(PERSON, face_mask=EMPTY).startswith("WARNING: nothing was blended.")


def test_shadow_nodes_report_an_empty_mask():
    ground = torch.full((N, H, W, 3), 0.5)
    ground[:, 30:70, 60:100] = 0.3
    run = lambda m, **kw: shadow.ShadowExtract.execute(ground, m, 40, 1.5, **kw)[-1]
    assert "WARNING" not in run(PERSON) and "blocks up to" in run(PERSON)
    assert run(EMPTY).startswith("WARNING: shadow_mask is empty")
    assert run(PERSON, exclude_mask=torch.ones(1, H, W)).startswith("WARNING: no shadow was found")
    lay = lambda density: shadow.ShadowComposite.execute(ground, density, 1.0, 1.5)[-1]
    assert lay(PERSON * 0.4) == "6 frames at 160x96"
    assert lay(EMPTY).startswith("WARNING: density is empty")


@pytest.mark.parametrize("node,name", [("Shadow Extract", "shadow_mask"), ("Shadow Composite", "density")])
def test_shadow_errors_name_the_node(node, name):
    short = torch.zeros(3, H, W)
    with pytest.raises(ValueError, match="^%s: %s has 3 frames" % (node, name)):
        if node == "Shadow Extract":
            shadow.ShadowExtract.execute(FILM, short, 8, 1.5)
        else:
            shadow.ShadowComposite.execute(FILM, short, 1.0, 1.5)


def test_moving_clean_plate_names_the_controls_it_ignores():
    run = lambda **kw: plate.TemporalCleanPlate.execute(FILM, PERSON, 2, 1, search_frames=1, **kw)[-1]
    assert "WARNING" not in run(camera="moving")
    assert run(camera="moving", edge_feather=4).startswith("WARNING: edge_feather had no effect")
    assert run(camera="moving", edge_feather=4, luma_match=0.5, subpixel_align=True).startswith(
        "WARNING: edge_feather, luma_match and subpixel_align had no effect")
    assert "had no effect" not in run(edge_feather=4)


# ---- Frame Patch

def patch(target=1, donor=0, polygon="10,10 50,10 50,50 10,50"):
    return plate.FramePatch.execute(FILM, target, donor, polygon, 2.0)


def test_frame_patch_says_what_it_did():
    assert patch()[-1] == "frame 1 patched from frame 0, x 9 to 51 and y 9 to 51"
    for given, why in ((dict(target=6), "target is 6, but the last frame is 5"),
                       (dict(donor=40), "donor is 40, but the last frame is 5"),
                       (dict(target=0), "target and donor are both 0"),
                       (dict(polygon="200,10 220,10 220,30"), "the polygon lies outside the 160x96 frame")):
        out, report = patch(**given)
        assert out is FILM and report == "WARNING: %s, so nothing was patched." % why


def test_frame_patch_reads_spaces_after_commas_and_explains_the_rest():
    assert torch.equal(patch(polygon="10, 10  50 ,10 50 , 50")[0], patch(polygon="10,10 50,10 50,50")[0])
    for polygon in ("", "10,10 50,10", "10 10 50 10 50 50", "10,10 50,10 50,fifty", "1.5,1 5,1 5,5"):
        with pytest.raises(ValueError, match="Frame Patch: polygon needs three or more corners"):
            patch(polygon=polygon)


# ---- Film Grain Match

def test_an_earlier_repair_outside_the_region_is_found():
    render = FILM.clone()
    render[:, 30:70, 60:100] += 0.2                                # the region's own edit
    region = mask()
    assert grain._left_out(FILM, render, region, 2) == []
    assert grain._left_out(FILM, render, region[:1].expand(N, -1, -1), 2) == []
    render[1:3, 5:15, 10:30] += 0.2                                # a repair made before
    assert grain._left_out(FILM, render, region, 2) == [1, 2]
    assert grain._left_out(render, render, region, 2) == []        # the repaired frames are connected to film


def test_a_raw_render_is_not_mistaken_for_an_earlier_repair():
    raw = (FILM + 0.05 * torch.sin(torch.arange(W) / 11)[:, None]).clamp(0, 1)
    assert grain._left_out(FILM, raw, mask(), 2) == []
