"""Cast shadows carry light loss, independent of the receiving surface."""
import pytest
import torch

from filmcomp import shadow


def test_density_and_foreground():
    mask = torch.zeros(2, 48, 48)
    mask[:, 17:31, 10:38] = 1
    fg = torch.zeros_like(mask)
    fg[:, 18:30, 26:30] = 1
    render = torch.full((*mask.shape, 3), 0.8)
    render[mask.bool()] = 0.4
    render[fg.bool()] = 0
    loss = shadow._density(render, mask, fg, 18, 1)
    assert loss[0, 24, 20].item() == pytest.approx(0.78, abs=0.005)
    assert loss[fg.bool()].count_nonzero() == 0
    assert loss[:, :8].count_nonzero() == 0
    assert torch.equal(loss[0], loss[1])


def test_no_lit_reference():
    m = torch.ones(1, 12, 12)
    assert not shadow._density(torch.rand(1, 12, 12, 3), m, m * 0, 8, 1).any()


def test_light_preserves_texture_and_color():
    rgb = torch.rand(2, 8, 9, 3)
    m = torch.full(rgb.shape[:3], 0.6)
    result = shadow._apply(rgb, m, 1)
    torch.testing.assert_close(shadow._linear(result), shadow._linear(rgb) * 0.4)
    assert torch.equal(shadow._apply(rgb, m, 0), rgb)
    assert not shadow._apply(rgb, m, 2).any()


def test_tint_matches_a_real_outdoor_shadow():
    # Transmitted light in the walker's shadow at White Sands (Example 04), against the clean plate.
    real = torch.tensor([0.191, 0.224, 0.359])
    luma = torch.tensor([0.2126, 0.7152, 0.0722])
    rgb = torch.full((1, 4, 4, 3), 0.8)
    loss = torch.full((1, 4, 4), 1 - float(real @ luma))
    light = shadow._linear(shadow._apply(rgb, loss, 1, 1.0)) / shadow._linear(rgb)
    torch.testing.assert_close(light[0, 0, 0], real, atol=0.006, rtol=0)


def test_tint_keeps_the_darkness_and_the_unshadowed_picture():
    luma = torch.tensor([0.2126, 0.7152, 0.0722])
    light = torch.linspace(0, 1, 101)
    for tint in (0.5, 1.0, 2.0):
        rgb = shadow._tinted(light, tint)
        assert ((rgb @ luma) - light).abs().max() < 0.015
        assert rgb[0].count_nonzero() == 0 and torch.equal(rgb[-1], torch.ones(3))
        assert (rgb[1:-1, 2] > rgb[1:-1, 1]).all() and (rgb[1:-1, 1] > rgb[1:-1, 0]).all()
    # 0 has to stay the render older workflows had
    rgb, loss = torch.rand(1, 8, 8, 3), torch.rand(1, 8, 8)
    loss[:, :4] = 0
    assert torch.equal(shadow._apply(rgb, loss, 0.7, 0.0), shadow._apply(rgb, loss, 0.7))
    assert torch.equal(shadow._apply(rgb, loss, 0.7, 1.0)[:, :4], rgb[:, :4])


def test_repair_and_validity(monkeypatch):
    monkeypatch.setattr(shadow.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(shadow.io, "NodeOutput", lambda x, ui=None: x)
    rgb = torch.rand(10, 12, 12, 3)
    m = torch.zeros(1, 12, 12)
    m[:, 4:9, 4:9] = 1
    valid = torch.ones_like(m)
    valid[:, 6, 6] = 0
    result = shadow.ShadowComposite.execute(rgb, m * 0, 1, 0, m, torch.ones_like(rgb[:1]), valid)
    expected = rgb.clone()
    expected[:, (m * valid)[0].bool()] = 1
    assert torch.equal(result, expected)
    with pytest.raises(ValueError, match="together"):
        shadow.ShadowComposite.execute(rgb, m, 1, 0, m)
    with pytest.raises(ValueError, match="frames"):
        shadow.ShadowExtract.execute(rgb, m.expand(2, -1, -1), 12, 1)


def test_shadow_moves_independently_of_source_texture(monkeypatch):
    monkeypatch.setattr(shadow.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(shadow.io, "NodeOutput", lambda x, ui=None: x)
    # The camera pans one way and the cast shadow crosses the grass the other way.
    texture = torch.linspace(0.25, 0.85, 64).expand(32, 64)
    plate = torch.stack([texture.roll(t, 1) for t in range(10)])[..., None].expand(-1, -1, -1, 3)
    mask = torch.zeros(10, 32, 64)
    for t in range(10):
        mask[t, 12:20, 30-t:46-t] = 1
    render = torch.full_like(plate, 0.8)
    render[mask.bool()] = 0.4
    loss = shadow.ShadowExtract.execute(render, mask, radius=16, softness=0)
    output = shadow.ShadowComposite.execute(plate, loss, strength=1, feather=0)
    assert torch.equal(output[mask == 0], plate[mask == 0])
    ratio = shadow._linear(output[mask == 1]) / shadow._linear(plate[mask == 1])
    torch.testing.assert_close(ratio, torch.full_like(ratio, 0.22005), atol=0.0001, rtol=0)
