"""Temporal plate seams must not reintroduce the removed performer."""
import cv2
import numpy as np
import pytest
import torch

from filmcomp import plate


@pytest.fixture
def render(monkeypatch):
    monkeypatch.setattr(plate.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(plate.io, "NodeOutput", lambda *outputs, **kwargs: outputs)
    return plate.TemporalCleanPlate.execute


def test_outside_feather_and_missing_donor(render):
    film = torch.full((2, 48, 64, 3), 0.25)
    film[1] = 0.75
    mask = torch.zeros(film.shape[:3])
    mask[0, 20:28, 18:26] = 1
    mask[:, 20:28, 48:54] = 1
    film[0, 20:28, 18:26] = 1
    out, valid, weight, _ = render(film, mask, 2, 1, edge_feather=5)
    assert (out[0, 18:30, 18:26] == 0.75).all()
    assert (weight[0, 24, 27:34].diff() < 0).all()
    assert not valid[:, 24, 50].any()
    assert torch.equal(out[weight == 0], film[weight == 0])
    assert weight[0, 24, 50] == 0
    assert weight[0, 24, 33] == 0
    assert torch.isfinite(out).all()


def test_local_match_uses_only_visible_background(render):
    film = torch.full((2, 64, 64, 3), 0.45)
    film[1] = 0.5
    mask = torch.zeros(film.shape[:3])
    mask[0, 26:38, 26:38] = 1
    film[0, 26:38, 26:38] = 1
    out, _, weight, _ = render(film, mask, 2, 1, luma_match=1)
    assert (out[0] - 0.45).abs().max() < 0.001
    assert not weight[0, :24].any()


def test_subpixel_registration_preserves_target_coordinates(render):
    rng = np.random.default_rng(21)
    ref = cv2.GaussianBlur(rng.random((128, 160), dtype=np.float32), (5, 5), 1)
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 0.6], [0, 1, -0.4]]), (160, 128))
    film = torch.from_numpy(np.stack([shifted, ref]))[..., None].repeat(1, 1, 1, 3)
    mask = torch.zeros(film.shape[:3])
    mask[0, 48:80, 60:100] = 1
    truth = film.clone()
    film[0, 48:80, 60:100] = 1
    raw, *_ = render(film, mask, 0, 1)
    fixed, *_ = render(film, mask, 0, 1, subpixel_align=True)
    assert (fixed - truth).abs().sum() < (raw - truth).abs().sum() * 0.5


def test_empty_excluded_and_flat_background(render):
    film = torch.full((2, 40, 40, 3), 0.4)
    mask = torch.zeros(film.shape[:3])
    out, valid, coverage, _ = render(film, mask, 2, 1)
    assert torch.equal(out, film) and valid.all() and not coverage.any()
    mask[0, 18:22, 18:22] = 1
    exclude = torch.zeros_like(mask)
    exclude[0, 19, 25] = 1
    _, _, coverage, _ = render(film, mask, 1, 1, exclude_mask=exclude, edge_feather=5, subpixel_align=True)
    assert coverage[0, 19, 25] == 0
    assert coverage[0, 20, 25] > 0
