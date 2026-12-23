import pytest
import torch

from filmcomp import look, plate


@pytest.fixture
def patch(monkeypatch):
    monkeypatch.setattr(plate.io, "NodeOutput", lambda out, ui=None: out)
    return plate.FramePatch.execute


def test_patch_footprint_and_feather(patch):
    frames = torch.zeros(3, 16, 16, 3)
    frames[0] = 1
    out = patch(frames, 1, 0, "3,3 3,12 12,12 12,3", 4)
    assert torch.equal(out[[0, 2]], frames[[0, 2]])
    assert not frames[1].any()
    assert (out[1, 7, 7] == 1).all()
    assert (out[1, 3, 7] == 0.5).all()
    assert not out[1, :2].any()


def test_patch_short_clip_and_boundary(patch):
    frames = torch.rand(2, 8, 8, 3)
    shape = "-2,-2 3,-2 3,3 -2,3"
    assert patch(frames, 150, 149, shape, 0) is frames
    out = patch(frames, 1, 0, shape, 0)
    assert torch.equal(out[1, :4, :4], frames[0, :4, :4])
    assert torch.equal(out[1, 4:], frames[1, 4:])
    with pytest.raises(ValueError):
        patch(frames, 1, 0, "1,1 5,1 2,2 1,5", 1)


def test_print_tint_preserves_luma_and_rejects_extremes():
    film = torch.full((1, 10, 10, 3), 0.5)
    film[..., 0] += 0.02
    film[:, :6] = 0
    tint = look._print_tint(film)
    assert look._luma(tint).abs() < 1e-6
    assert (tint[0] - tint[1]).item() == pytest.approx(0.02)
    assert torch.equal(look._print_tint(film * 0), torch.zeros(3))


def test_print_removes_color_seam(monkeypatch):
    monkeypatch.setattr(look.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(look.io, "NodeOutput", lambda *args, **kwargs: args)
    frames = torch.rand(10, 16, 16, 3)
    film = torch.full_like(frames, 0.5)
    run = look.MatchFilmLook.execute
    assert torch.equal(run(frames, film, False, 1, 0)[0], frames)
    out = run(frames, film, False, 1, 0, True)[0]
    assert torch.allclose(out, look._luma(frames)[..., None])
