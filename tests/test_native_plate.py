"""Putting a finished proxy back onto its full-size plate: Composite to Source Resolution and its frame helper."""
import json

import numpy as np
import pytest
import torch

from filmcomp import camera
from filmcomp.camera import _native_frame, _pixel_scale, _shifted


def test_pixel_center_mapping_with_camera_and_margins():
    track = {"matrices": [[[1, 0, 2], [0, 1, -1], [0, 0, 1]]]}
    transform = _pixel_scale(2, 2) @ np.linalg.inv(_shifted(track, 0, 8, 8))
    np.testing.assert_allclose(transform @ [12, 10, 1], [4.5, 6.5, 1])


def test_native_plate_unchanged_outside_mask():
    plate = np.random.default_rng(0).random((64, 80, 3), dtype=np.float32)
    finished = np.ones((32, 40, 3), np.float32)
    mask = np.zeros((32, 40), np.float32)
    mask[10:20, 12:25] = 1
    result = _native_frame(plate, finished, mask, _pixel_scale(2, 2))
    np.testing.assert_array_equal(result[:, :12], plate[:, :12])
    np.testing.assert_allclose(result[27, 32], 1)


def test_moving_crop_preserves_fine_detail_and_holdout():
    plate = np.full((64, 80, 3), 0.5, np.float32)
    finished = plate[::2, ::2].copy()
    crop = np.full((32, 32, 3), 0.5, np.float32)
    crop[::2] = 0.8
    crop[1::2] = 0.2
    mask = np.zeros((32, 40), np.float32)
    for x in (2, 22):
        detail = (crop, mask.copy(), x, 8, 16, 16)
        result = _native_frame(plate, finished, mask, _pixel_scale(2, 2), detail)
        np.testing.assert_array_equal(result, plate)
        detail[1][8:24, x:x + 16] = 1
        result = _native_frame(plate, finished, mask, _pixel_scale(2, 2), detail)
        assert result[30, 2*x + 16, 0] > 0.7
        assert result[31, 2*x + 16, 0] < 0.3
        np.testing.assert_array_equal(result[:10], plate[:10])


def _shot(n=3, h=32, w=48, pan=4):
    """A proxy that pans, its double-size plate, and a coverage block on the stabilized canvas."""
    track = {"width": w, "height": h, "matrices": [np.array([[1, 0, pan * t], [0, 1, 0], [0, 0, 1]], float) for t in range(n)]}
    plate = torch.rand(n, 2 * h, 2 * w, 3, generator=torch.Generator().manual_seed(0)) * 0.2 + 0.2
    ox, oy, cw, ch = camera._margins(track)
    coverage = torch.zeros(1, ch, cw)
    coverage[0, oy + 8:oy + 24, ox + 16:ox + 32] = 1
    return track, plate, torch.full((n, h, w, 3), 0.8), coverage


@pytest.fixture
def composite(monkeypatch):
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kw: args)
    return lambda *args, **kw: camera.CompositeToPlate.execute(*args, **kw)[0]


def test_composite_to_source_follows_the_camera_and_keeps_the_rest_of_the_plate(composite):
    track, plate, finished, coverage = _shot()
    out = composite(plate, finished, track, coverage)
    assert out.shape == plate.shape
    for t in range(len(plate)):
        x = 2 * (16 - 4 * t)            # the block sits still on the canvas, so it moves back against the pan
        assert torch.allclose(out[t, 20:44, x + 4:x + 28], torch.tensor(0.8), atol=1e-3)
        assert torch.equal(out[t, :, x + 44:], plate[t, :, x + 44:])
        assert torch.equal(out[t, :6], plate[t, :6])


def test_composite_to_source_takes_coverage_the_size_of_the_proxy(composite):
    track, plate, finished, _ = _shot(pan=-4)
    assert camera._margins(track)[0] > 0                    # the canvas has an offset, which this coverage doesn't
    coverage = torch.zeros(3, 32, 48)
    coverage[:, 8:24, 16:32] = 1
    out = composite(plate, finished, track, coverage)
    assert torch.allclose(out[0, 20:44, 36:60], torch.tensor(0.8), atol=1e-3)
    assert torch.equal(out[0, :6], plate[0, :6])


def test_composite_to_source_adds_detail_from_the_crop_only_when_asked(composite):
    track, plate, finished, coverage = _shot()
    crop = torch.full((3, 32, 32, 3), 0.8)
    crop[:, ::2], crop[:, 1::2] = 1.0, 0.6
    H, W = coverage.shape[1:]
    x, y = (int(v[0]) for v in np.nonzero(coverage[0].numpy())[::-1])
    box = json.dumps({"w": 16, "h": 16, "W": W, "H": H, "xy": [[x, y]] * 3})
    extra = dict(crop=crop, box=box, detail_mask=coverage.expand(3, -1, -1))
    plain, detailed = (composite(plate, finished, track, coverage, use_detail=on, **extra) for on in (False, True))
    assert torch.equal(plain, composite(plate, finished, track, coverage))
    middle = detailed[0, 26:38, 42:54, 0]
    assert float(plain[0, 26:38, 42:54].std()) < 1e-3 < 0.1 < float(middle.std())
    assert float(middle.mean()) == pytest.approx(0.8, abs=0.02)
    asks = camera.CompositeToPlate.check_lazy_status
    assert asks(use_detail=False, crop=None) == [] and asks(use_detail=True, crop=crop) == ["box", "detail_mask"]


@pytest.mark.parametrize("change, message", [
    (dict(finished=torch.zeros(2, 32, 48, 3)), "match the track and plate length"),
    (dict(plate=torch.zeros(3, 64, 64, 3)), "same framing and aspect ratio"),
    (dict(coverage=torch.zeros(1, 20, 20)), "on the stabilized canvas"),
    (dict(coverage=_shot()[3].expand(2, -1, -1)), "one coverage mask or one per frame"),
    (dict(crop=torch.zeros(3, 8, 8, 3)), "connect crop, box and detail_mask together"),
])
def test_composite_to_source_refuses_inputs_that_do_not_belong_together(composite, change, message):
    track, plate, finished, coverage = _shot()
    with pytest.raises(ValueError, match=message):
        composite(**{**dict(plate=plate, finished=finished, track=track, coverage=coverage), **change})
