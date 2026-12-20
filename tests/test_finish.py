"""Finish Shot should match the individual passes, including their order and seed."""
import copy

import pytest
import torch

from filmcomp import film_grain, profile
from filmcomp.finish import FinishShot
from filmcomp.motion import MatchMotionBlur
from filmcomp.profile import AnalyzeFilm, ApplyFilmProfile


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setattr(profile.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(profile.io, "NodeOutput", lambda *args, **kw: args)


@pytest.fixture
def film():
    rng = torch.Generator().manual_seed(123)
    base = torch.tensor([0.18, 0.5, 0.82]).repeat_interleave(64).view(1, 1, 192, 1)
    return base + torch.tensor([0.02, 0., -0.01]) + torch.randn(6, 128, 192, 3, generator=rng) * 0.015


@pytest.fixture
def render():
    # Sharp moving detail in front of a smooth backdrop that needs grain.
    frame = torch.linspace(0.05, 0.95, 96).view(96, 1, 1).expand(96, 144, 3).clone()
    frame[24:72, 20:68] = torch.rand(48, 48, 1, generator=torch.Generator().manual_seed(39))
    return torch.stack([frame.roll(6 * t, 1) for t in range(5)])


def unexpected(*args, **kwargs):
    pytest.fail("Ran a disabled or unnecessary measurement")


def test_reference_and_profile_match_the_individual_passes(film, render, monkeypatch):
    p, _ = AnalyzeFilm.execute(film)
    original = copy.deepcopy(p)
    source, scan = render.clone(), film.clone()
    graded, _ = ApplyFilmProfile.execute(render, p, grain_strength=0)
    blurred, _ = MatchMotionBlur.execute(graded, 0.5, 9, 2.)
    expected, _ = ApplyFilmProfile.execute(blurred, p, tone_strength=0, color_strength=0, optics_strength=0, seed=17)
    assert not torch.equal(graded, blurred) and not torch.equal(blurred, expected)
    direct, report = FinishShot.execute(render, reference=film, seed=17)
    assert "Motion blur" in report and "reference" in report
    torch.testing.assert_close(direct, expected)
    monkeypatch.setattr(profile, "_measure_reference", unexpected)
    reused, report = FinishShot.execute(render, profile=p, seed=17)
    assert "film profile" in report
    torch.testing.assert_close(reused, expected)
    assert torch.equal(render, source) and torch.equal(film, scan) and original == p


@pytest.mark.parametrize("tone,color,optics,grain", [
    (True, True, True, True), (True, False, False, False), (False, True, False, False),
    (False, False, True, False), (False, False, False, True),
])
def test_only_enabled_passes_are_measured(film, render, monkeypatch, tone, color, optics, grain):
    p, _ = AnalyzeFilm.execute(film)
    expected, _ = ApplyFilmProfile.execute(render, p, tone_strength=float(tone), color_strength=0.5 * color,
                                           optics_strength=float(optics), grain_strength=float(grain))
    for enabled, module, fn in [(tone, profile.look, "_tone_points"), (color, profile, "_palette"),
                                (optics, profile.optics, "_measure"), (grain, profile.profile_grain, "measure_scales")]:
        if not enabled:
            monkeypatch.setattr(module, fn, unexpected)
    actual, _ = FinishShot.execute(render, reference=film, tone=tone, color=color, optics=optics,
                                   motion_blur=False, grain=grain)
    torch.testing.assert_close(actual, expected)


def test_images_only_uses_stock_after_motion(render):
    stock = film_grain.FilmGrain.STOCKS[-1]
    blurred, _ = MatchMotionBlur.execute(render, 0.5, 9, 2.)
    expected, _ = film_grain.FilmGrain.execute(blurred, stock, film_grain.FROM_STOCK, 1., 1., 1., 1., 1., 17)
    actual, report = FinishShot.execute(render, stock=stock, seed=17)
    torch.testing.assert_close(actual, expected)
    assert stock in report and "need a reference" in report
    assert not torch.equal(actual, FinishShot.execute(render, stock=stock, seed=18)[0])


@pytest.mark.parametrize("source", ["reference", "stock"])
def test_mix_once_after_all_passes_and_preserve_alpha(film, render, source):
    rgba = torch.cat([render, render[..., :1]], -1)
    before = rgba.clone()
    args = {"reference": film} if source == "reference" else {}
    full, _ = FinishShot.execute(rgba, **args)
    assert torch.equal(full[..., 3], before[..., 3])
    masks = torch.linspace(0., 1., len(rgba)).view(-1, 1, 1).expand(-1, 12, 18)
    actual, _ = FinishShot.execute(rgba, mask=masks, strength=0.6, **args)
    torch.testing.assert_close(actual, torch.lerp(before, full, masks[:, :1, :1, None] * 0.6))
    static, _ = FinishShot.execute(rgba, mask=masks[1], **args)
    torch.testing.assert_close(static, torch.lerp(before, full, 0.25))
    assert torch.equal(rgba, before)


def test_bypass_and_motion_alone_do_not_analyze(film, render, monkeypatch):
    monkeypatch.setattr(profile, "_measure_reference", unexpected)
    assert FinishShot.execute(render, reference=film, strength=0)[0] is render
    args = dict(reference=film, tone=False, color=False, optics=False, grain=False)
    assert FinishShot.execute(render, motion_blur=False, **args)[0] is render
    torch.testing.assert_close(FinishShot.execute(render, **args)[0], MatchMotionBlur.execute(render, 0.5, 9, 2.)[0])


@pytest.mark.parametrize("n", [1, 2])
def test_short_shots_keep_grain_but_skip_motion(render, n):
    frames = render[:n]
    result, report = FinishShot.execute(frames)
    assert "Motion blur skipped" in report and not torch.equal(result, frames)
    assert torch.equal(result, FinishShot.execute(frames, motion_blur=False)[0])
    assert FinishShot.execute(frames, grain=False)[0] is frames


def test_missing_grain_does_not_silently_apply_a_stock(film, render):
    p, _ = AnalyzeFilm.execute(film, "off")
    result, text = FinishShot.execute(render, profile=p, tone=False, color=False, optics=False, motion_blur=False)
    assert "Grain skipped" in text and torch.equal(result, render)
    flat = torch.full_like(film[:1], 0.5)
    result, text = FinishShot.execute(render, reference=flat, tone=False, color=False, optics=False, motion_blur=False)
    assert "No reliable grain samples in the reference" in text and torch.equal(result, render)


@pytest.mark.parametrize("h,w", [(8, 12), (12, 64), (15, 960), (32, 2048), (96, 14)])
def test_small_frames_skip_optical_flow(h, w):
    images = torch.rand(3, h, w, 3)
    result, text = FinishShot.execute(images, grain=False)
    assert torch.equal(result, images) and "too small for optical flow" in text


def test_bfloat16_motion_blur_preserves_precision_and_alpha(render):
    frames = torch.cat((render, torch.rand_like(render[..., :1])), dim=-1).bfloat16()
    expected, _ = FinishShot.execute(frames.float(), grain=False)
    result, report = FinishShot.execute(frames, grain=False)
    assert "Motion blur, shutter" in report and result.dtype == frames.dtype
    assert torch.equal(result, expected.bfloat16())
    assert torch.equal(result[..., 3], frames[..., 3])


def test_invalid_inputs(film, render):
    with pytest.raises(ValueError, match="either reference or profile"):
        FinishShot.execute(render, reference=film, profile={})
    with pytest.raises(ValueError, match="film profile"):
        FinishShot.execute(render, profile={})
    with pytest.raises(ValueError, match="mask has 2 frames"):
        FinishShot.execute(render, mask=torch.ones(2, 16, 16))
    with pytest.raises(ValueError, match="Finish Shot reference"):
        FinishShot.execute(render, reference=film[:0])
    with pytest.raises(ValueError, match="RGB"):
        FinishShot.execute(render[..., :1])
