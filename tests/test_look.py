import re
import types

import pytest

from filmcomp import composite, look, motion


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
    (motion, motion.MatchMotionBlur, "shutter", 0.5),
])
def test_finishing_defaults_follow_the_recipe(monkeypatch, module, node, name, default):
    # Film Grain Match adds grain and Match Film Optics softens later in the recipe, so a newly placed node does neither.
    # Match Motion Blur defaults to a 180-degree film shutter.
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
def test_color_strength_zero_leaves_the_output_as_before(run, monkeypatch, tone):
    # Saved workflows have no color_strength: at its default of 0 the color step must not run at all, and the output
    # must be what the tone curve alone gives (the frames themselves with tone off).
    import torch

    def never(*args, **kwargs):
        raise AssertionError("the color step ran at color_strength 0")

    monkeypatch.setattr(look, "_color_match", never)
    monkeypatch.setattr(look, "_apply_color", never)
    render, film = _clip(1), _blue(_clip(2))
    expected = render
    if tone:
        lut, _ = look._tone_lut(look._luma(look._sample(film)), look._luma(look._sample(render)))
        expected = look.MatchFilmLook._grade(render, lut, 1.0).clamp(0, 1)
    assert torch.equal(run(render, film, tone, 1.0, 0.0, False)[0], expected)
    assert torch.equal(run(render, film, tone, 1.0, 0.0, False, 0.0)[0], expected)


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
    assert _spread(out) / _spread(render) <= look.SATURATION_RANGE[1] + 0.05
    assert "cast limited" in text


def _spread(x):
    rgb = x.reshape(-1, 3)
    y = look._luma(rgb)
    return look._spread(rgb, y, look._chroma_bands(rgb, y)[0])


def _saturated(clip, k):
    """The clip with its chroma around luma scaled by k: luma unchanged, saturation k times as much."""
    y = look._luma(clip)[..., None]
    return (y + k * (clip - y)).clamp(0, 1)


@pytest.mark.parametrize("k, bound", [(5.0, 1), (0.2, 0)])
def test_saturation_gain_is_limited_both_ways(run, k, bound):
    # The film's colors spread 5 times as far as the render's, or a fifth as far: the gain stops at the range's ends.
    render = _clip(1)
    film = _saturated(_clip(2), k)
    raw = _spread(film) / _spread(render)
    assert (raw > look.SATURATION_RANGE[1]) if bound else (raw < look.SATURATION_RANGE[0])
    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    limit = look.SATURATION_RANGE[bound]
    color = next(line for line in text.splitlines() if line.startswith("Color: "))
    assert ("saturation x%.2f" % limit) in color and color.endswith(", limited")
    assert _spread(out) / _spread(render) == pytest.approx(limit, rel=0.1)


def test_color_strength_scales_the_saturation_gain(run):
    # At half strength the gain goes half way to the clamped x1.25: x1.125.
    render, film = _clip(1), _saturated(_clip(2), 5.0)
    out, text = run(render, film, False, 1.0, 0.0, False, 0.5)[:2]
    gain = float(re.search(r"saturation x(\d\.\d+)", text).group(1))
    assert gain == pytest.approx(1.125, abs=0.006)
    assert _spread(out) / _spread(render) == pytest.approx(1.125, rel=0.08)


def test_color_is_measured_after_the_tone_curve(run, monkeypatch):
    # Each band should compare matched tones, so the render is measured as the tone curve leaves it.
    import torch
    seen = {}
    real = look._color_match

    def spy(film, rend, strength):
        seen["rend"] = rend
        return real(film, rend, strength)

    monkeypatch.setattr(look, "_color_match", spy)
    render, film = _clip(1) * 0.6 + 0.2, _blue(_clip(2))
    run(render, film, True, 1.0, 0.0, False, 1.0)
    rs = look._sample(render)
    lut, _ = look._tone_lut(look._luma(look._sample(film)), look._luma(rs))
    assert torch.equal(seen["rend"], look.MatchFilmLook._grade(rs, lut, 1.0))
    assert not torch.equal(seen["rend"], rs)


@pytest.mark.parametrize("level", [0.01, 0.99])
def test_saturation_is_unchanged_when_the_film_has_no_mid_tones(run, level):
    # An all-dark or all-white reference has no mid-tone color to measure: the saturation stays as it is.
    import torch
    # The render runs from black to white, so it shares the film's tones and a cast is still matched there.
    ramp = torch.linspace(0, 1, 128).expand(4, 96, 128)[..., None]
    render = (ramp + 0.03 * torch.nn.functional.interpolate(
        torch.randn(4, 3, 3, 4, generator=torch.Generator().manual_seed(1)), (96, 128),
        mode="bilinear").movedim(1, -1)).clamp(0, 1)
    film = torch.full_like(render, level)
    film[..., 2] = min(level + 0.01, 1.0)
    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    assert "saturation unchanged (too few mid-tones to measure)" in text
    assert _spread(out) / _spread(render) == pytest.approx(1.0, abs=0.05)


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
    assert float((look._luma(out) - look._luma(render)).abs().max()) < 0.01 / 255


def test_band_fill_interpolates_gaps_and_leaves_ends_neutral():
    import torch
    v = torch.tensor([[0.0], [2.0], [0.0], [6.0], [0.0], [0.0], [0.0], [0.0]]).expand(-1, 3)
    ok = torch.tensor([False, True, False, True, False, False, False, False])
    out = look._fill_bands(v, ok)[:, 0].tolist()
    assert out == [0.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0]


def _hued(seed, red, cyan, n=4, h=64, w=96):
    """Half gray blocks, a quarter red, a quarter cyan, each colored block's chroma scaled by red or cyan (None leaves
    that hue out), on a smooth mid-tone luma with a little grain. Returns the clip and each pixel's block kind."""
    import torch
    g = torch.Generator().manual_seed(seed)
    lum = 0.3 + 0.4 * torch.nn.functional.interpolate(torch.rand(n, 1, 4, 6, generator=g), (h, w), mode="bilinear")
    kind = torch.randint(0, 4, (n, 1, h // 8, w // 8), generator=g).float()
    kind = (torch.nn.functional.interpolate(kind, (h, w), mode="nearest")[:, 0].long() - 1).clamp(min=0)   # 0 gray
    size = torch.nn.functional.interpolate(0.03 + 0.05 * torch.rand(n, 1, h // 8, w // 8, generator=g), (h, w),
                                           mode="nearest")[:, 0, ..., None]
    dirs = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    dirs = dirs - look._luma(dirs)[:, None]
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp(min=1e-6)
    scale = torch.tensor([0.0, red or 0.0, cyan or 0.0])
    grain = 0.004 * torch.randn(n, h, w, 3, generator=g)
    rgb = lum[:, 0, ..., None] + size * scale[kind][..., None] * dirs[kind] + grain - look._luma(grain)[..., None]
    return rgb.clamp(0, 1), kind


def _chroma_of(x, where):
    return float((x - look._luma(x)[..., None]).norm(dim=-1)[where].mean())


def test_each_hue_gets_its_own_saturation_gain(run):
    # The film's reds are about 0.6 times as saturated as the render's, its cyans about as saturated: one gain would
    # move both. Each hue goes to the film's own ratio for that hue (its blocks differ in size and saturation, and grain
    # adds a little to the weaker chroma, hence the tolerance).
    render, kind = _hued(1, 1.0, 1.0)
    film, film_kind = _hued(2, 0.6, 1.0)
    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    for k in (1, 2):
        want = _chroma_of(film, film_kind == k) / _chroma_of(render, kind == k)
        assert _chroma_of(out, kind == k) / _chroma_of(render, kind == k) == pytest.approx(want, abs=0.08)
    assert _chroma_of(out, kind == 1) / _chroma_of(render, kind == 1) < 0.7
    color = next(line for line in text.splitlines() if line.startswith("Color: "))
    assert re.search(r"saturation x\d\.\d\d \(film chroma [\d.]+, render [\d.]+\); by hue: red x0\.6\d, cyan x1\.\d\d", color)
    assert float((look._luma(out) - look._luma(render)).abs().max()) < 1e-3


def test_a_hue_only_the_render_shows_gets_the_overall_gain(run, monkeypatch):
    # Reds 0.6 times as saturated in the film, greens about the same, and cyan only in the render. The cyan takes the
    # overall gain, which lies between the other two.
    film = _palette(1, {"gray": 0.5, "red": 0.25, "green": 0.25}, {"red": 0.06, "green": 0.10})
    render = _palette(2, {"gray": 0.4, "red": 0.2, "green": 0.2, "cyan": 0.2}, {"red": 0.10, "green": 0.10, "cyan": 0.10})
    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    color = next(line for line in text.splitlines() if line.startswith("Color: "))
    assert re.search(r"; by hue: red x\d\.\d\d, green x\d\.\d\d$", color)   # red and green have their own gain, cyan doesn't
    real = look._hue_gains
    monkeypatch.setattr(look, "_hue_gains", lambda *args: ([args[2]] * len(look.HUE_NAMES),
                                                            [False] * len(look.HUE_NAMES),
                                                            [0.0] * len(look.HUE_NAMES)))
    overall = run(render, film, False, 1.0, 0.0, False, 1.0)[0]
    monkeypatch.setattr(look, "_hue_gains", real)
    c = render - look._luma(render)[..., None]
    red, green, cyan = (((look._hue(c) - h + 3) % 6 - 3).abs().lt(0.3) & (c.norm(dim=-1) > 0.05) for h in (0, 2, 3))
    assert _chroma_of(out, cyan) == pytest.approx(_chroma_of(overall, cyan), rel=0.01)
    assert _chroma_of(out, red) < 0.85 * _chroma_of(overall, red)         # reds and greens keep their own gain
    assert _chroma_of(out, green) > 1.1 * _chroma_of(overall, green)


@pytest.mark.parametrize("missing", ["film", "render"])
def test_a_hue_only_one_clip_shows_leaves_the_overall_gain_alone(run, missing):
    # Reds about as saturated in both clips, and cyan in one of them only. That clip has twice as much color in the frame,
    # which read as twice the saturation: x0.50 with cyan in the render, and x1.25 with it in the film.
    film, _ = _hued(2, 1.0, None if missing == "film" else 1.0)
    render, _ = _hued(1, 1.0, None if missing == "render" else 1.0)
    assert _overall(run(render, film, False, 1.0, 0.0, False, 1.0)[1])[0] == pytest.approx(1.0, abs=0.12)


def test_saturation_changes_smoothly_across_hue_bands():
    import torch
    # The gains from the red-and-cyan pair above, applied to every hue at one chroma: no step at a band's edge.
    render, _ = _hued(1, 1.0, 1.0)
    film, _ = _hued(2, 0.6, 1.0)
    color, _ = look._color_match(film, render, 1.0)
    a = torch.linspace(0, 2 * torch.pi, 721)[:-1]
    c = torch.stack([torch.cos(a), torch.cos(a - 2 * torch.pi / 3), torch.cos(a + 2 * torch.pi / 3)], dim=-1)
    ramp = (0.5 + 0.06 * (c - look._luma(c)[:, None]))[None, None]
    out = look._apply_color(ramp, *color, ramp)
    chroma = (out - look._luma(out)[..., None]).norm(dim=-1).flatten()
    step = (chroma - chroma.roll(1)).abs()
    assert float(chroma.max() / chroma.min()) > 1.3          # the gains differ by hue
    assert float(step.max()) < 0.001                          # a hard step between bands would be about 0.02


def _red_patches(seed, share, n=4, h=96, w=128, chroma=(0.12, 0.12), grain=0.004):
    """Mid-tone luma with a little grain, and red patches over `share` of the frame, each of a chroma drawn from the
    `chroma` range."""
    import torch
    g = torch.Generator().manual_seed(seed)
    lum = 0.3 + 0.4 * torch.nn.functional.interpolate(torch.rand(n, 1, 4, 6, generator=g), (h, w), mode="bilinear")
    red = (torch.rand(n, 1, h // 4, w // 4, generator=g) < share).float()
    red = red * (chroma[0] + (chroma[1] - chroma[0]) * torch.rand(n, 1, h // 4, w // 4, generator=g))
    red = torch.nn.functional.interpolate(red, (h, w), mode="nearest")[:, 0, ..., None]
    d = torch.tensor([1.0, 0.0, 0.0])
    d = d - look._luma(d)
    grain = grain * torch.randn(n, h, w, 3, generator=g)
    return (lum[:, 0, ..., None] + red * d / d.norm() + grain - look._luma(grain)[..., None]).clamp(0, 1)


def _own_hue_gains(film, render, measured=False):
    """Each hue band's gain at strength 1 with an overall gain of 1, so only the band's own measurement shows (and,
    with `measured`, which bands were measured)."""
    f, r = film.reshape(-1, 3)[::7], render.reshape(-1, 3)[::7]
    fy, ry = look._luma(f).clamp(0, 1), look._luma(r).clamp(0, 1)
    fm, rm = look._fill_bands(*look._chroma_bands(f, fy)), look._fill_bands(*look._chroma_bands(r, ry))
    gains, _, done = look._hue_gains(look._hue_bands(f, fy, fm), look._hue_bands(r, ry, rm), 1.0,
                                     (look._hue_floor(film), look._hue_floor(render)))
    return (gains, done) if measured else gains


def _overall(text):
    """The report's overall saturation gain, and the film and render chroma it gives."""
    return tuple(map(float, re.search(r"saturation x([\d.]+) \(film chroma ([\d.]+), render ([\d.]+)\)", text).groups()))


@pytest.mark.parametrize("share", [0.3, 0.5, 0.7])
def test_the_overall_saturation_does_not_follow_how_much_is_colored(run, share):
    # Reds 0.7 times as saturated in the film, over the same share of both clips, with the same grain. The ratio of the
    # median pixels' distances from their luma band's median read about x1.0: at 30% and 70% that pixel is grain. At 50%
    # each band's median falls on the gray or on the red by chance, in each clip on its own, and one pair of clips can
    # still read x0.5 or x1.2, hence the middle of nine pairs.
    import statistics
    seen = []
    for seed in range(9):
        film = _red_patches(100 + seed, share, n=6, chroma=(0.105, 0.105), grain=0.01)
        render = _red_patches(200 + seed, share, n=6, chroma=(0.15, 0.15), grain=0.01)
        seen.append(_overall(run(render, film, False, 1.0, 0.0, False, 1.0)[1]))
    gain, film_chroma, render_chroma = (statistics.median(v) for v in zip(*seen))
    assert gain == pytest.approx(0.7, abs=0.05)
    assert film_chroma / render_chroma == pytest.approx(gain, abs=0.05)   # the chroma it shows explains the gain


def _wall(share, seed, warm=0.0, n=4, h=96, w=128):
    """Gray from dark to light with the same red over `share` of the width and a little grain, and where the red is."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(0.2, 0.8, h)[None, :, None, None].expand(n, h, w, 3) + 0
    red = torch.arange(w) < round(share * w)
    for amount, where in ((torch.tensor([30.0, -8.0, -8.0]) / 255, red), (warm * torch.tensor([1.0, 0.0, -1.0]), red | True)):
        x[:, :, where] += amount - look._luma(amount)
    return (x + 0.01 * torch.randn(x.shape, generator=g)).clamp(0, 1), red


@pytest.mark.parametrize("warm", [0.0, 8 / 255])
@pytest.mark.parametrize("film_share, render_share", [(0.3, 0.3), (0.45, 0.55), (0.5, 0.5), (0.2, 0.6), (0.6, 0.2),
                                                      (0.3, 0.7), (0.1, 0.5)])
def test_a_colored_surface_is_not_a_cast(run, film_share, render_share, warm):
    # The same red wall over different shares of the two clips, and in the render also a warm cast. Only the cast should
    # go. The medians sit on the wall in one clip and on the gray in the other, up to 39 codes apart (#140).
    film, _ = _wall(film_share, 1)
    render, red = _wall(render_share, 2, warm)
    right, _ = _wall(render_share, 2)
    out, text = run(render, film, False, 1.0, 0.0, False, 1.0)[:2]
    for part in (red, ~red):
        off = (out - right)[:, 8:-8, part].mean((0, 1, 2))           # away from the darkest and brightest rows
        assert float(off.norm()) * 255 < 0.7
    assert "cast limited" not in text
    assert _overall(text)[0] == pytest.approx(1.0, abs=0.03)


def test_a_band_that_shares_little_follows_its_neighbors(run):
    # A red wall covers 70% of the film's shadows and none of the render's, which have a warm cast in every tone. Moving
    # the render's gray onto the wall would share more color in the shadows alone, but not with the other tones.
    import torch
    (film, _), (render, _), (right, _) = _wall(0.0, 1), _wall(0.0, 2, 8 / 255), _wall(0.0, 2)
    wall = torch.tensor([30.0, -8.0, -8.0]) / 255
    film[:, :24, :90] += wall - look._luma(wall)
    out = run(render, film, False, 1.0, 0.0, False, 1.0)[0]
    assert float((out - right)[:, 2:20].mean((0, 1, 2)).norm()) * 255 < 0.7


def test_the_overall_saturation_ignores_a_hue_the_clips_show_on_different_things(run):
    # Cyan as saturated in both clips, and reds that are strong in the film (a car) and a faint wash of every strength in
    # the render. The reds' levels agree on no gain, so the cyan sets the overall figure.
    film = _hue_scene(1, {"gray": (0.6, None, 0, 0), "cyan": (0.2, 180, 0.03, 0.09), "red": (0.2, 0, 0.10, 0.30)})
    render = _hue_scene(2, {"gray": (0.6, None, 0, 0), "cyan": (0.2, 180, 0.03, 0.09), "red": (0.2, 0, 0.02, 0.05)})
    assert _overall(run(render, film, False, 1.0, 0.0, False, 1.0)[1])[0] == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("film_share, render_share", [(0.01, 0.10), (0.02, 0.06), (0.15, 0.02), (0.05, 0.15)])
@pytest.mark.parametrize("chroma", [(0.12, 0.12), (0.04, 0.16)])
def test_a_hue_over_more_of_one_clip_keeps_its_gain(film_share, render_share, chroma, monkeypatch):
    # The same reds in both clips over different areas. Measured over every pixel in the band, which is mostly nearly
    # gray, the figure followed the area (film 1% red against render 10% gave red x0.72); compared as the same share
    # of each clip's most colored pixels, reds of a range of chroma did (film 5% against 15% gave x0.75).
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)   # no lean toward the overall gain: the band's own measurement
    red = _own_hue_gains(_red_patches(1, film_share, chroma=chroma), _red_patches(2, render_share, chroma=chroma))[0]
    assert red == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("k", [0.85, 1.8])   # within SATURATION_RANGE once inverted
def test_one_hue_scaled_alone_gets_that_hues_gain(k, monkeypatch):
    # The render's reds alone k times as saturated as the film's. Measured on the pixels past a fixed floor, scaling
    # the reds up pushed more mildly red pixels past it, and their median barely moved: x1.8 read as x1.1.
    import torch
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)   # no lean toward the overall gain: the band's own measurement
    film = _red_patches(1, 0.06)
    y = look._luma(film)[..., None]
    reds = (film - y).norm(dim=-1, keepdim=True) > 0.05
    render = torch.where(reds, y + k * (film - y), film).clamp(0, 1)
    gains = _own_hue_gains(film, render)
    assert gains[0] == pytest.approx(1 / k, rel=0.06)
    assert all(g == pytest.approx(1.0, abs=0.02) for g in gains[1:])


@pytest.mark.parametrize("in_film", [False, True])
def test_a_large_red_object_in_one_clip_barely_moves_the_hue(in_film, monkeypatch):
    # Muted reds over 15% of both clips, and in one clip a strongly red object over 2% of the frame, a tenth of its
    # colored reds (a passing truck). Taken from the top of the band, the measurement followed the object: x0.64 on a
    # shipped clip whose two halves differ by a red truck.
    import torch
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)
    film, render = _red_patches(1, 0.15, chroma=(0.03, 0.07)), _red_patches(2, 0.15, chroma=(0.03, 0.07))
    d = torch.tensor([1.0, 0.0, 0.0])
    d = (d - look._luma(d)) / (d - look._luma(d)).norm()
    target = film if in_film else render
    target[:, 30:46, 40:56] = (look._luma(target[:, 30:46, 40:56])[..., None] + 0.3 * d).clamp(0, 1)
    assert _own_hue_gains(film, render)[0] == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("in_film", [False, True])
def test_a_small_saturated_object_in_one_clip_leaves_the_hue_alone(in_film, monkeypatch):
    # Muted reds over 15% of both clips, and in one clip a strongly red object over 0.35% of the frame (a sign, a
    # taillight). Taking the band's high point from 0.2% of the clip let the object set it, and the muted reds that
    # already matched went from x1.0 to x0.57.
    import torch
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)
    film, render = _red_patches(1, 0.15, chroma=(0.03, 0.07)), _red_patches(2, 0.15, chroma=(0.03, 0.07))
    d = torch.tensor([1.0, 0.0, 0.0])
    d = (d - look._luma(d)) / (d - look._luma(d)).norm()
    target = film if in_film else render
    target[:, 40:46, 60:66] = (look._luma(target[:, 40:46, 60:66])[..., None] + 0.3 * d).clamp(0, 1)
    assert _own_hue_gains(film, render)[0] == pytest.approx(1.0, abs=0.08)


def test_a_colorful_clip_with_little_gray_still_gets_gains_per_hue():
    # 20% gray, 40% red, 40% cyan; only the render's reds are too saturated. The floor taken from the 25th percentile
    # landed in the colors themselves, every band fell back, and the cyans were desaturated with the reds.
    import torch

    def scene(seed, red, cyan, n=4, h=96, w=128):
        g = torch.Generator().manual_seed(seed)
        lum = 0.35 + 0.3 * torch.rand(n, 1, h // 8, w // 8, generator=g)
        lum = torch.nn.functional.interpolate(lum, (h, w), mode="bilinear")[:, 0, ..., None]
        kind = torch.multinomial(torch.tensor([0.2, 0.4, 0.4]), n * (h // 8) * (w // 8), replacement=True,
                                 generator=g).view(n, 1, h // 8, w // 8).float()
        kind = torch.nn.functional.interpolate(kind, (h, w), mode="nearest")[:, 0].long()
        dirs = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        dirs = dirs - look._luma(dirs)[:, None]
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp(min=1e-6)
        grain = 0.004 * torch.randn(n, h, w, 3, generator=g)
        amount = torch.tensor([0.0, red, cyan])[kind][..., None]
        return (lum + amount * dirs[kind] + grain - look._luma(grain)[..., None]).clamp(0, 1)

    color, info = look._color_match(scene(1, 0.06, 0.09), scene(2, 0.10, 0.09), 1.0)
    gains = dict(zip(look.HUE_NAMES, color[2].tolist()))
    assert gains["red"] == pytest.approx(0.6, abs=0.06)
    assert gains["cyan"] == pytest.approx(1.0, abs=0.06)


def _palette(seed, shares, chroma, n=4, h=96, w=128, grain=0.004):
    """Blocks of gray and colored surfaces in the given shares, each color at its chroma (or, for a (low, high) pair, a
    chroma drawn per block from that range), on a smooth mid-tone luma, with chroma grain of the given standard
    deviation (blurred a little, as film grain is)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    dirs = {"gray": [0.0, 0.0, 0.0], "red": [1.0, 0.0, 0.0], "green": [0.0, 1.0, 0.0], "cyan": [0.0, 1.0, 1.0]}
    names = list(shares)
    lum = 0.35 + 0.3 * torch.rand(n, 1, h // 8, w // 8, generator=g)
    lum = torch.nn.functional.interpolate(lum, (h, w), mode="bilinear")[:, 0, ..., None]
    kind = torch.multinomial(torch.tensor([shares[k] for k in names]), n * (h // 8) * (w // 8), replacement=True,
                             generator=g).view(n, 1, h // 8, w // 8).float()
    kind = torch.nn.functional.interpolate(kind, (h, w), mode="nearest")[:, 0].long()
    d = torch.tensor([dirs[k] for k in names])
    d = d - look._luma(d)[:, None]
    d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-6)
    z = torch.nn.functional.avg_pool2d(torch.randn(n, 3, h, w, generator=g), 3, 1, 1).permute(0, 2, 3, 1) * 3 * grain
    lo = torch.tensor([float(chroma.get(k, 0.0)[0] if isinstance(chroma.get(k), tuple) else chroma.get(k, 0.0))
                       for k in names])
    hi = torch.tensor([float(chroma.get(k, 0.0)[1] if isinstance(chroma.get(k), tuple) else chroma.get(k, 0.0))
                       for k in names])
    pick = torch.nn.functional.interpolate(torch.rand(n, 1, h // 8, w // 8, generator=g), (h, w), mode="nearest")[:, 0]
    amount = (lo[kind] + (hi - lo)[kind] * pick)[..., None]
    return (lum + amount * d[kind] + z - look._luma(z)[..., None]).clamp(0, 1)


def test_a_palette_whose_band_median_sits_off_neutral_gets_gains_per_hue():
    # Gray, red and green: both colors lie on one side of neutral in blue, so each luma band's median sits off neutral
    # and gray pixels measure as colored by that much. A floor taken from the clip's own deviations rose past every
    # color and all hues fell back to one gain; the chroma noise between neighboring pixels doesn't see the median.
    shares = {"gray": 0.4, "red": 0.35, "green": 0.25}
    film = _palette(1, shares, {"red": 0.06, "green": 0.085})
    render = _palette(2, shares, {"red": 0.10, "green": 0.085})
    rgb = render.reshape(-1, 3)
    y = look._luma(rgb).clamp(0, 1)
    med = look._fill_bands(*look._chroma_bands(rgb, y))
    assert float(med.norm(dim=1).max()) > look._hue_floor(render)    # gray sits further from the median than the floor
    color, _ = look._color_match(film, render, 1.0)
    gains = dict(zip(look.HUE_NAMES, color[2].tolist()))
    assert gains["red"] == pytest.approx(0.6, abs=0.06)
    assert gains["green"] == pytest.approx(1.0, abs=0.06)


@pytest.mark.parametrize("film_grain, render_grain", [(0.008, 0.002), (0.002, 0.008)])
def test_grain_in_one_clip_leaves_matching_hues_alone(film_grain, render_grain, monkeypatch):
    # The same picture, one clip with chroma grain (a film reference) and one nearly clean (a render). Cut at each
    # clip's own noise floor, the grainy clip dropped its mildly colored pixels and read the hues as more saturated:
    # x1.07 to x1.22 where 1.00 is right. Each hue here is measured, not left at the overall gain.
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)
    shares = {"gray": 0.4, "red": 0.2, "green": 0.2, "cyan": 0.2}
    chroma = {"red": (0.015, 0.08), "green": (0.015, 0.08), "cyan": (0.015, 0.08)}
    gains, measured = _own_hue_gains(_palette(1, shares, chroma, grain=film_grain),
                                     _palette(1, shares, chroma, grain=render_grain), measured=True)
    for name in ("red", "green", "cyan"):
        b = look.HUE_NAMES.index(name)
        assert measured[b] and gains[b] == pytest.approx(1.0, abs=0.08), name   # measured, not left at the overall gain


def test_a_matching_hue_survives_oversaturated_reds_and_a_grainy_film(run):
    # The render's reds twice as saturated as the film's, its cyans the same, and grain in the film. Starting the
    # matched floors from the overall gain (about 0.7) cut the render's cyans below the band's minimum, and the cyans
    # went gray with the reds: 20.4 to 14.9 against the film's 20.5. Grain this strong still reads the film's cyans
    # about a tenth more saturated, hence the tolerance.
    shares = {"gray": 0.5, "red": 0.25, "cyan": 0.25}
    film = _palette(1, shares, {"red": 0.08, "cyan": 0.08}, grain=0.016)
    render = _palette(1, shares, {"red": 0.16, "cyan": 0.08}, grain=0.002)
    out = run(render, film, False, 1.0, 0.0, False, 1.0)[0]
    c = render - look._luma(render)[..., None]
    cyan = (look._hue(c) - 3).abs() < 0.5
    cyan &= c.norm(dim=-1) > 0.05
    assert _chroma_of(out, cyan) / _chroma_of(render, cyan) == pytest.approx(1.0, abs=0.12)


def test_a_clean_low_color_clip_scaled_by_one_factor_reads_that_factor_in_every_hue(monkeypatch):
    # A clean 8-bit clip with little color, against itself with its chroma at 0.7. Both clips' noise floors sit at the
    # 3-code minimum, so they don't scale with the gain; settled from 1 alone, two hues stopped at x0.83 and x0.84 (on
    # the shipped convertible pair a 1.2 change read x0.64).
    import torch
    monkeypatch.setattr(look, "HUE_SHARE", 0.0)
    g = torch.Generator().manual_seed(1)
    n, h, w = 6, 96, 128
    lum = 0.3 + 0.4 * torch.nn.functional.interpolate(torch.rand(n, 1, 6, 8, generator=g), (h, w), mode="bilinear")
    hue = torch.nn.functional.interpolate(torch.rand(n, 1, 12, 16, generator=g), (h, w), mode="bilinear")[:, 0] * 6.283
    size = 0.004 * -torch.log(torch.rand(n, h, w, generator=g).clamp(min=1e-6))
    c = torch.stack([torch.cos(hue), torch.cos(hue - 2.094), torch.cos(hue + 2.094)], -1) * size[..., None]
    picture = (lum[:, 0, ..., None] + c - look._luma(c)[..., None]).clamp(0, 1)
    y = look._luma(picture)[..., None]
    render = (picture * 255).round() / 255
    film = ((y + 0.7 * (picture - y)).clamp(0, 1) * 255).round() / 255
    f, r = film.reshape(-1, 3)[::7], render.reshape(-1, 3)[::7]
    fy, ry = look._luma(f).clamp(0, 1), look._luma(r).clamp(0, 1)
    fm, rm = look._fill_bands(*look._chroma_bands(f, fy)), look._fill_bands(*look._chroma_bands(r, ry))
    gains = look._hue_gains(look._hue_bands(f, fy, fm), look._hue_bands(r, ry, rm), 0.7,
                            (look._hue_floor(film), look._hue_floor(render)))[0]
    assert all(gain == pytest.approx(0.7, abs=0.08) for gain in gains)


def _hue_scene(seed, parts, n=4, h=96, w=128, grain=0.003):
    """8-bit blocks on a smooth mid-tone luma: parts maps a name to (share, hue in degrees or None for gray, chroma
    low, chroma high), the chroma drawn per block, with a little chroma grain."""
    import math
    import torch
    g = torch.Generator().manual_seed(seed)
    lum = 0.35 + 0.3 * torch.nn.functional.interpolate(torch.rand(n, 1, h // 8, w // 8, generator=g), (h, w),
                                                       mode="bilinear")[:, 0, ..., None]
    names = list(parts)
    kind = torch.multinomial(torch.tensor([parts[k][0] for k in names]), n * (h // 8) * (w // 8), replacement=True,
                             generator=g).view(n, 1, h // 8, w // 8).float()
    kind = torch.nn.functional.interpolate(kind, (h, w), mode="nearest")[:, 0].long()
    lo, hi = torch.tensor([parts[k][2] for k in names]), torch.tensor([parts[k][3] for k in names])
    pick = torch.nn.functional.interpolate(torch.rand(n, 1, h // 8, w // 8, generator=g), (h, w), mode="nearest")[:, 0]
    dirs = []
    for k in names:
        if parts[k][1] is None:
            dirs.append(torch.zeros(3))
            continue
        a = math.radians(parts[k][1])
        v = torch.tensor([math.cos(a), math.cos(a - 2.094), math.cos(a + 2.094)])
        dirs.append((v - look._luma(v)) / (v - look._luma(v)).norm())
    z = grain * torch.randn(n, h, w, 3, generator=g)
    picture = lum + (lo[kind] + (hi - lo)[kind] * pick)[..., None] * torch.stack(dirs)[kind] + z - look._luma(z)[..., None]
    return (picture.clamp(0, 1) * 255).round() / 255


def test_an_off_center_hue_keeps_its_gain_beside_an_empty_band(run):
    # Cyan at 204 degrees, part way to blue, as saturated in both clips, beside reds twice too saturated in the render.
    # Blending cyan's gain toward blue's (no blue to measure, so the overall gain, about 0.5) by hue distance alone took
    # it from 24.0 to 18.4.
    film = _hue_scene(1, {"gray": (0.40, None, 0, 0), "red": (0.42, 0, 0.05, 0.05), "cyan": (0.18, 204, 0.094, 0.094)})
    render = _hue_scene(1, {"gray": (0.40, None, 0, 0), "red": (0.42, 0, 0.10, 0.10), "cyan": (0.18, 204, 0.094, 0.094)})
    out = run(render, film, False, 1.0, 0.0, False, 1.0)[0]
    c = render - look._luma(render)[..., None]
    cyan = ((look._hue(c) - 3.4).abs() < 0.3) & (c.norm(dim=-1) > 0.05)
    assert _chroma_of(out, cyan) / _chroma_of(render, cyan) == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("start", [0, 2])
def test_the_shipped_convertible_car_keeps_about_its_saturation(run, start):
    # The red car matches the film in the shipped convertible pair, over a faint warm wash on the road that doesn't.
    # Settling the band's gain by the median of its level ratios followed the wash to the top of the range: red x1.21,
    # the car 38% over the film, and x1.06 or x1.22 with the frames sampled.
    import os
    import av
    import torch

    def frames(name):
        path = os.path.join(os.path.dirname(__file__), "..", "example_workflows", "media", name)
        with av.open(path) as clip:
            x = torch.stack([torch.from_numpy(f.to_ndarray(format="rgb24")).float() / 255
                             for i, f in enumerate(clip.decode(video=0)) if i % 8 == start])
        return torch.nn.functional.interpolate(x.movedim(-1, 1), scale_factor=0.5, mode="area").movedim(1, -1)

    text = run(frames("convertible_h3_render.mp4"), frames("convertible.mp4"), True, 1.0, 0.0, False, 1.0)[1]
    color = next(line for line in text.splitlines() if line.startswith("Color: "))
    overall = float(re.search(r"saturation x(\d\.\d+)", color).group(1))
    red = re.search(r"red x(\d\.\d+)", color)   # listed when it isn't about the overall gain
    assert (float(red.group(1)) if red else overall) == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("k", [0.5, 0.7])
def test_a_muted_render_gets_the_limit_in_every_hue(k):
    # The shipped traffic clip against itself with its chroma at k: the overall gain should be about the limit, x1.25,
    # and every hue should gain. Searched only inside the limits, a hue whose right gain lay past them found a chance
    # fit there, as low as x0.72, and went grayer while the rest got more saturated. The base colors come from what the
    # two clips share, which is less exact than the medians when the content is the same.
    import os
    import av
    import torch
    path = os.path.join(os.path.dirname(__file__), "..", "example_workflows", "media", "traffic.mp4")
    with av.open(path) as clip:
        frames = [torch.from_numpy(f.to_ndarray(format="rgb24")).float() / 255 for f in clip.decode(video=0)]
    film = torch.stack([frames[i] for i in torch.linspace(0, len(frames) - 1, 12).round().long().tolist()])
    film = torch.nn.functional.interpolate(film.movedim(-1, 1), scale_factor=0.5, mode="area").movedim(1, -1)
    y = look._luma(film)[..., None]
    render = ((y + k * (film - y)).clamp(0, 1) * 255).round() / 255
    color, info = look._color_match(film, render, 1.0)
    assert 1.2 <= float(re.search(r"saturation x([\d.]+)", info).group(1)) <= 1.25
    assert all(float(g) > 1.05 for g in color[2])
