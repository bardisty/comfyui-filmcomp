"""Crop a Fixed Box can take its box from the mask: the whole mask, in the canvas's shape, inside the frame."""

import json

import pytest
import torch
from hypothesis import given, strategies as st

from filmcomp import crop, ops


def region(H, W, *boxes, n=1):
    m = torch.zeros(n, H, W)
    for x0, y0, x1, y1 in boxes:
        m[:, y0:y1, x0:x1] = 1
    return m


def inside(outer, x0, y0, x1, y1):
    x, y, w, h = outer
    return x <= x0 and y <= y0 and x + w >= x1 and y + h >= y1


@given(st.integers(64, 400), st.integers(64, 400), st.data(), st.floats(0, 2), st.integers(4, 48), st.integers(4, 48))
def test_the_box_holds_the_mask_and_stays_in_the_frame(H, W, data, margin, cw, ch):
    x0, y0 = data.draw(st.integers(0, W - 4)), data.draw(st.integers(0, H - 4))
    x1, y1 = data.draw(st.integers(x0 + 1, W)), data.draw(st.integers(y0 + 1, H))
    width, height = 32 * cw, 32 * ch
    (x, y, w, h), notes, warnings = crop._mask_box(region(H, W, (x0, y0, x1, y1)), margin, width, height)
    assert 0 <= x and 0 <= y and x + w <= W and y + h <= H
    assert inside((x, y, w, h), x0, y0, x1, y1)
    # its shape is the canvas's whenever a box of that shape around the mask fits the frame
    shape = width / height
    needed = max(x1 - x0, (y1 - y0) * shape, 32), max(y1 - y0, (x1 - x0) / shape, 32)
    if needed[0] <= W and needed[1] <= H and max(32, 32 * shape) <= W and max(32, 32 / shape) <= H:
        assert abs(w - h * shape) <= 1 + shape          # whole pixels


def test_margin_and_center():
    (x, y, w, h), notes, warnings = crop._mask_box(region(720, 1280, (600, 300, 700, 400)), 0.5, 512, 512)
    assert (x, y, w, h) == (575, 275, 150, 150) and not notes and not warnings
    (x, y, w, h), *_ = crop._mask_box(region(720, 1280, (0, 300, 100, 400)), 0.5, 512, 512)
    assert (x, y, w, h) == (0, 275, 150, 150)           # moved in from the edge, not cut


def test_a_box_too_large_for_the_frame_gives_up_its_margin_first():
    mask = region(720, 1280, (100, 200, 700, 800 - 100))
    (x, y, w, h), notes, warnings = crop._mask_box(mask, 1.0, 512, 512)
    assert (w, h) == (720, 720) and notes == ["the margin was reduced to fit the frame"]


def test_every_frame_counts_and_specks_do_not():
    mask = torch.cat([region(400, 600, (100, 100, 200, 200)), region(400, 600, (300, 150, 400, 250))])
    (x, y, w, h), notes, _ = crop._mask_box(mask, 0.0, 768, 384)
    assert inside((x, y, w, h), 100, 100, 400, 250) and w == pytest.approx(2 * h, abs=1) and not notes
    mask[0, 390:395, 590:595] = 1
    again, notes, _ = crop._mask_box(mask, 0.0, 768, 384)
    assert again == (x, y, w, h) and notes == ["left out 1 speck of the mask, the largest at (590, 390)"]


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(ops.comfy.utils, "common_upscale", lambda x, w, h, *_: torch.nn.functional.interpolate(
        x, size=(h, w), mode="bilinear"))
    monkeypatch.setattr(crop.io, "NodeOutput", lambda *args, ui=None: (*args, ui))
    monkeypatch.setattr(crop.ui, "PreviewText", lambda text: text)

    def fixed(mask, width=512, height=512, **kwargs):
        frames = torch.rand(2, *(mask.shape[1:] if mask is not None else (96, 160)), 3)
        result = crop.FixedBoxCrop.execute(frames, 0, 0, 64, 64, width, height, mask=mask, **kwargs)
        return json.loads(result[2]), result[-1]
    return fixed


def test_typed_numbers_stay_the_default(run):
    b, _ = run(region(96, 160, (100, 50, 140, 90)))
    assert (b["xy"][0], b["w"], b["h"]) == ([0, 0], 64, 64)


def test_the_node_uses_the_mask(run):
    b, report = run(region(96, 160, (100, 50, 140, 90)), box_from="mask", margin=0.0)
    assert (b["xy"], b["w"], b["h"]) == ([[100, 50]] * 2, 40, 40) and "WARNING" not in report


def test_a_mask_that_cannot_fit_the_canvas_names_one_that_does(run):
    mask = region(720, 1280, (100, 200, 1100, 500))
    b, report = run(mask, 768, 768, box_from="mask")
    assert inside((*b["xy"][0], b["w"], b["h"]), 100, 200, 1100, 500)
    assert "WARNING: the crop is stretched." in report
    w, h = map(int, report.split("with a ")[1].split(" canvas")[0].split("x"))
    assert "WARNING" not in run(mask, w, h, box_from="mask")[1]


def test_a_mask_with_the_canvas_margins_points_to_mark_unseen(run):
    _, report = run(region(96, 160, (0, 0, 8, 96), (150, 0, 160, 96), (60, 40, 90, 60)), 512, 320, box_from="mask")
    assert report.startswith("WARNING: the mask reaches every edge of the frame") and "turn off mark_unseen" in report


def test_mask_mode_needs_a_mask_with_something_in_it(run):
    with pytest.raises(ValueError, match="connect a mask"):
        run(None, box_from="mask")
    with pytest.raises(ValueError, match="empty in every frame"):
        run(torch.zeros(1, 96, 160), box_from="mask")
