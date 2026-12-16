import types

import pytest

from filmcomp import composite, look


class _Kind:
    """Stands in for io.Float, io.Image and so on: Input() records the name and keyword arguments."""

    def __init__(self, kind):
        self.kind = kind

    def Input(self, name, **kwargs):
        return {"kind": self.kind, "name": name, **kwargs}

    def Output(self, **kwargs):
        return kwargs

    def __getattr__(self, name):
        return name


class _RecordingIO(types.SimpleNamespace):
    def Schema(self, **kwargs):
        return kwargs

    def __getattr__(self, kind):
        return _Kind(kind)


def _inputs(module, node, monkeypatch):
    monkeypatch.setattr(module, "io", _RecordingIO())
    return {spec["name"]: spec for spec in node.define_schema()["inputs"]}


@pytest.mark.parametrize("module, node, name, default", [
    (composite, composite.ReplacementComposite, "grain", 0.0),
    (look, look.MatchFilmLook, "soften", 0.0),
])
def test_finishing_defaults_follow_the_recipe(monkeypatch, module, node, name, default):
    # Film Grain Match adds grain and Match Film Optics softens later in the recipe, so a newly placed node does neither.
    spec = _inputs(module, node, monkeypatch)[name]
    assert spec["default"] == default
    assert spec["min"] <= default <= spec["max"]


def _clip(seed, n=4, h=48, w=64):
    """Smooth luma from 0.03 to 0.93 with gentle color variation around neutral."""
    import torch
    g = torch.Generator().manual_seed(seed)
    lum = torch.nn.functional.interpolate(torch.rand(n, 1, 6, 8, generator=g), (h, w), mode="bilinear")[:, 0]
    tint = torch.nn.functional.interpolate(torch.randn(n, 3, 3, 4, generator=g), (h, w), mode="bilinear").movedim(1, -1)
    return (0.03 + 0.9 * lum[..., None] + 0.03 * (tint - look._luma(tint)[..., None])).clamp(0, 1)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(look.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(look.io, "NodeOutput", lambda *args, **kwargs: args)
    return look.MatchFilmLook.execute


def _band_cast(x):
    rgb = x.reshape(-1, 3)
    return look._chroma_bands(rgb, look._luma(rgb))


def _blue(clip):
    import torch
    d = torch.tensor([0.0, 0.0, 0.03])
    return (clip + d - look._luma(d)).clamp(0, 1)


def test_color_strength_default_matches_saved_workflows(monkeypatch):
    spec = _inputs(look, look.MatchFilmLook, monkeypatch)
    names = list(spec)
    assert names[-1] == "color_strength" and names.index("monochrome_print") == len(names) - 2
    assert spec["color_strength"]["default"] == 0.0 and spec["color_strength"]["optional"]


@pytest.mark.parametrize("tone", [True, False])
def test_color_strength_zero_is_bit_identical(run, tone):
    import torch
    render, film = _clip(1), _blue(_clip(2))
    before = run(render, film, tone, 1.0, 0.0, False)[0]
    assert torch.equal(run(render, film, tone, 1.0, 0.0, False, 0.0)[0], before)


def test_color_matches_a_known_cast(run):
    # A neutral render against a film of different content with a blue cast of about 7 codes in every tone.
    render, film = _clip(1), _blue(_clip(2))
    fm, fok = _band_cast(film)

    def error(x):
        m, ok = _band_cast(x)
        k = ok & fok
        return float((m[k] - fm[k]).norm(dim=1).mean()) * 255

    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    assert error(render) > 6
    # The darkest and brightest bands the render barely shows get no cast, and the smoothing carries some of that
    # into their neighbors, so the match isn't exact there.
    assert error(out) < 3
    assert float((look._luma(out) - look._luma(render)).abs().max()) < 1e-3   # color only, luma kept
    half = run(render, film, False, 1.0, 0.0, False, 0.5)[0]
    assert error(out) < error(half) < error(render)
    assert "Color: " in text


def test_color_limits_hold_against_a_tinted_reference(run):
    import torch
    render = _clip(1)
    sunset = (_clip(3) * torch.tensor([1.45, 1.0, 0.5])).clamp(0, 1)
    out, text = run(render, sunset, False, 1.0, 0.0, False, 1.0)[:2]
    rm, rok = _band_cast(render)
    om, _ = _band_cast(out)
    assert float((om - rm)[rok].norm(dim=1).max()) <= look.CAST_LIMIT * 1.05
    def spread(x):
        rgb = x.reshape(-1, 3)
        y = look._luma(rgb)
        return look._spread(rgb, y, look._chroma_bands(rgb, y)[0])

    assert spread(out) / spread(render) <= look.SATURATION_RANGE[1] + 0.05
    assert "cast limited" in text


def test_clipped_whites_stay_in_range(run):
    import torch
    frames = _clip(1)
    frames[:, :12] = 1.0
    frames[:, 12:24] = torch.tensor([1.0, 0.97, 0.85])
    sunset = (_clip(3) * torch.tensor([1.45, 1.0, 0.5])).clamp(0, 1)
    for ref in (_blue(_clip(2)), sunset):
        out = run(frames, ref, False, 1.0, 0.0, False, 1.0)[0]
        assert torch.equal(out[:, :12], frames[:, :12])
        assert 0 <= float(out.min()) and float(out.max()) <= 1
        # With tone on, white is brought down to the film's ceiling first: it must still stay neutral.
        plain = run(frames, ref, True, 1.0, 0.0, False)[0]
        out = run(frames, ref, True, 1.0, 0.0, False, 1.0)[0]
        assert torch.equal(out[:, :12], plain[:, :12])
        assert 0 <= float(out.min()) and float(out.max()) <= 1


def test_clipped_white_stays_neutral_when_the_film_has_warm_highlights(run):
    import torch
    frames = _clip(1, n=4, h=128, w=128)
    frames[:, :40] = 1.0                                   # a clipped sky, enough to measure the top band
    film = _clip(2, n=4, h=128, w=128) * 0.92
    film[:, :40] = torch.tensor([0.98, 0.92, 0.80]) * 0.94  # warm highlights below white
    out = run(frames, film, True, 1.0, 0.0, False, 1.0)[0]
    sky = out[:, :40]
    assert float((sky - look._luma(sky)[..., None]).abs().max()) < 1e-6


def test_monochrome_print_ignores_color_strength(run):
    import torch
    render, film = _clip(1), _blue(_clip(2))
    plain, _ = run(render, film, True, 1.0, 0.0, True)[:2]
    out, text = run(render, film, True, 1.0, 0.0, True, 1.0)[:2]
    assert torch.equal(out, plain)
    assert "monochrome_print" in text


def test_color_keeps_luma_when_a_band_holds_several_colors(run):
    import torch
    # Per-channel medians of foliage, skin and sky in one band have luma; the cast must not carry it.
    g = torch.Generator().manual_seed(4)
    colors = torch.tensor([[0.30, 0.50, 0.25], [0.62, 0.45, 0.38], [0.40, 0.48, 0.62]])
    pick = torch.randint(0, 3, (4, 48, 64), generator=g)
    render = (colors[pick] + 0.01 * torch.randn(4, 48, 64, 3, generator=g)).clamp(0, 1)
    film = _clip(2) * 0.2 + 0.36
    out = run(render, film, False, 1.0, 0.0, False, 1.0)[0]
    assert float((look._luma(out) - look._luma(render)).abs().mean()) < 0.2 / 255


def test_band_fill_interpolates_gaps_and_leaves_ends_neutral():
    import torch
    v = torch.tensor([[0.0], [2.0], [0.0], [6.0], [0.0], [0.0], [0.0], [0.0]]).expand(-1, 3)
    ok = torch.tensor([False, True, False, True, False, False, False, False])
    out = look._fill_bands(v, ok)[:, 0].tolist()
    assert out == [0.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0]
