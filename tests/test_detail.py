"""The detail pass should never draw a second silhouette."""
import pytest
import torch

from filmcomp import detail, ops


@pytest.fixture
def composite(monkeypatch):
    monkeypatch.setattr(detail.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(detail.io, "NodeOutput", lambda *outputs, ui=None: outputs)

    def run(base, paste, mask, **kwargs):
        opts = dict(strength=0.85, radius=1.6, inset=3, edge_protection=1.0, motion_protection=0.75)
        return detail.DetailComposite.execute(base, paste, mask, **{**opts, **kwargs})

    return run


def test_shifted_contour_rejected_even_inside_matte(composite):
    base = torch.full((1, 32, 64, 3), 0.8)
    base[:, :, 24:] = 0.15
    paste = base.roll(6, dims=2)
    mask = torch.ones(1, 32, 64)
    out, weight = composite(base, paste, mask)
    assert weight[:, :, 23:32].max() < 0.01
    assert (out - base).abs()[:, :, 23:32].max() < 0.001
    assert weight[0, 15, 50] > 0.8
    _, unprotected = composite(base, paste, mask, edge_protection=0)
    assert unprotected[0, 15, 30] > 0.8


def test_weight_is_interior_and_refinement_preserves_color(composite):
    base = torch.tensor([0.3, 0.4, 0.6]).expand(2, 48, 48, 3)
    paste = base.clone() + 0.1
    paste[:, ::2] += 0.025
    paste[:, 1::2] -= 0.025
    mask = torch.zeros(1, 48, 48)
    mask[:, 4:44, 4:44] = 1
    limit = torch.ones_like(mask)
    limit[:, :, :12] = 0
    out, w = composite(base, paste, mask, limit_mask=limit)
    assert not w[:, :, :15].any() and not w[:, :7].any()
    assert torch.equal(base[w == 0], out[w == 0])
    delta = (out - base)[:, 16:32, 20:36]
    assert delta.abs().mean() > 0.015
    assert delta.mean().abs() < 1e-5
    torch.testing.assert_close(delta[..., 0], delta[..., 2])


def test_motion_across_batch_boundary(composite, monkeypatch):
    base = torch.full((10, 20, 28, 3), 0.25)
    base[8:] += 0.4
    mask = torch.ones(1, 10, 14)
    _, weight = composite(base, base, mask)
    assert weight[7:9].max() < 0.22
    assert weight[6].min() > 0.84 and weight[9].min() > 0.84
    monkeypatch.setattr(ops, "BATCH", 3)
    _, split = composite(base, base, mask)
    torch.testing.assert_close(weight, split)


def test_empty_bypass_and_short_inputs(composite):
    base = torch.rand(4, 24, 32, 3)
    mask = torch.ones(base.shape[:3])
    for m, strength in [(mask, 0), (mask * 0, 1)]:
        out, weight = composite(base, base[:1], m, strength=strength)
        assert torch.equal(base, out) and not weight.any()
    with pytest.raises(ValueError, match="refined has 2 frames"):
        composite(base, base[:2], mask)
    with pytest.raises(ValueError, match="limit_mask has 3 frames"):
        composite(base, base, mask, limit_mask=mask[:3])



def test_face_only_keeps_costume_and_missing_frames(composite):
    base = torch.full((9, 40, 64, 3), 0.4)
    paste = base.clone()
    paste[:, ::2] += 0.08
    paste[:, :10, 50:] = 0.9
    head = torch.ones(base.shape[:3])
    face = torch.zeros_like(head)
    face[:, 12:36, 20:44] = 1
    face[1] = 0
    face[:, :10, 50:] = 0.1
    out, weight = composite(base, paste, head, face_mask=face,
                            holdout_frames="4-5", holdout_fade=1, edge_protection=0)
    assert torch.equal(out[face <= 0.5], base[face <= 0.5])
    assert torch.equal(out[4:6], base[4:6])
    assert not weight[1].any()
    assert not weight[:, :15].any()
    assert (out[0] - base[0]).abs().max() > 0.02
    torch.testing.assert_close(weight[3], weight[2] * 0.5)
    torch.testing.assert_close(weight[6], weight[7] * 0.5)
    with pytest.raises(ValueError, match="face_mask has 2 frames"):
        composite(base, paste, head, face_mask=face[:2])
