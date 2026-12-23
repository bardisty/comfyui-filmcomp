"""Masks go straight in and out of the nodes that people used to wrap in mask conversions."""

import json

import pytest
import torch

from filmcomp import camera, crop, ops, plate

N, H, W = 5, 96, 160


@pytest.fixture(autouse=True)
def comfy(monkeypatch):
    monkeypatch.setattr(ops.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(ops.comfy.utils, "common_upscale", lambda x, w, h, *_: torch.nn.functional.interpolate(
        x, size=(h, w), mode="bicubic"))
    monkeypatch.setattr(ops.io, "NodeOutput", lambda *args, ui=None: (*args, ui))
    monkeypatch.setattr(crop.ui, "PreviewText", lambda text: text)


def box(n=N, grid=(1, 1)):
    return json.dumps(dict(w=40, h=32, xy=[[4 * t, 8] for t in range(n)], W=W, H=H, grid=grid))


def cut(**kwargs):
    given = dict(box=box(), index=0, width=80, height=64)
    return crop.CropWithBox.execute(**{**given, **kwargs})


def test_a_mask_is_cropped_like_an_image():
    """As MaskToImage, Crop With Box and ImageToMask did."""
    images, mask = torch.rand(N, H, W, 3), torch.rand(N, H // 2, W // 2)
    both, m, _ = cut(images=images, mask=mask)
    alone, empty, _ = cut(images=images)
    wired, *_ = cut(images=mask[..., None].expand(-1, -1, -1, 3))
    assert torch.equal(both, alone) and torch.equal(m, wired[..., 0]) and m.shape == (N, 64, 80)
    black, again, report = cut(mask=mask)
    assert torch.equal(again, m) and report == "5 frames, cropped to 80x64"
    assert black.shape == (N, 64, 80, 3) and not black.any() and empty.shape == m.shape and not empty.any()


def test_a_single_frame_and_a_clip_line_up():
    images, mask = torch.rand(N, H, W, 3), torch.rand(1, H, W)
    still, m, report = cut(images=images[:1], mask=mask, index=3)
    assert torch.equal(m[0], cut(mask=mask, index=3)[1][0]) and still.shape[0] == m.shape[0] == 1
    assert report == "1 image, cropped to 80x64 with the box of frame 3"
    clip, m, _ = cut(images=images, mask=mask)                     # one mask for the whole shot, with a moving box
    assert m.shape[0] == N and torch.equal(m[2], cut(mask=mask, index=2)[1][0])
    padded, m, _ = cut(images=images, mask=mask, box=box(grid=(8, 1)))
    assert len(padded) == len(m) == 9 and torch.equal(m[-1], m[N - 1])


def test_the_warning_names_the_input_that_is_too_long():
    long = N + 3
    assert "WARNING: images has 8 frames" in cut(images=torch.rand(long, H, W, 3), mask=torch.rand(1, H, W))[-1]
    assert "WARNING: mask has 8 frames" in cut(images=torch.rand(1, H, W, 3), mask=torch.rand(long, H, W))[-1]


def test_crop_with_box_needs_something_to_crop():
    with pytest.raises(ValueError, match="connect images, a mask or both"):
        cut()
    with pytest.raises(ValueError, match="mask has 3 frames but the shot has 5"):
        cut(images=torch.rand(N, H, W, 3), mask=torch.rand(3, H, W))


@pytest.mark.parametrize("still", [False, True])
def test_gaps_are_what_inverting_and_thresholding_valid_gave(still):
    film = torch.rand(N, H, W, 3)
    person = torch.zeros(N, H, W)
    for t in range(N):
        x = 40 if still else 40 + 8 * t                            # behind someone who never moves, nothing is seen
        person[t, 30:60, x:x + 24] = 1
    for moving in (False, True):
        _, valid, _, gaps, _ = plate.TemporalCleanPlate.execute(film, person, 0, 1, search_frames=4,
                                                                camera="moving" if moving else "locked off")
        assert torch.equal(gaps, (1 - valid > 0.01).float())
        assert bool(gaps.any()) or not still
    nothing = plate.TemporalCleanPlate.execute(film, torch.zeros_like(person), 0, 1)
    assert nothing[3].shape == (N, H, W) and not nothing[3].any()


def test_clean_static_area_cleans_the_whole_canvas_without_a_mask():
    """The same result as the mask Example 01 used to build: a solid one, stabilized with mark_unseen on."""
    film = torch.rand(N, H, W, 3)
    track = dict(model=camera.MODELS[2], reference=2, width=W, height=H,
                 matrices=[[[1, 0, 6.0 * (t - 2)], [0, 1, 0], [0, 0, 1]] for t in range(N)])
    canvas, solid, *_ = camera.Stabilize.execute(film, track, camera.Stabilize.MASK_MODES[0], True,
                                                 mask=torch.ones(1, H, W))
    assert canvas.shape[2] > W
    clean = lambda **kw: plate.CleanStaticArea.execute(canvas, 2, 1, 0, 4.0, 50, fill_unseen=True, track=track, **kw)
    (a, cleaned_a, _), (b, cleaned_b, _) = clean(), clean(mask=solid)
    assert torch.equal(a, b) and torch.equal(cleaned_a, cleaned_b) and cleaned_a.min() > 0.999
