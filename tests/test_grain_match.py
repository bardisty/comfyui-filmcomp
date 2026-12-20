"""Film Grain Match's full-frame mode (no region): a render of any length and size gets grain on every frame, measured
on the film as given, with grain that keeps its size in the picture, and without lifting blacks."""
import math
import re

import pytest
import torch
import torch.nn.functional as F

import comfy.model_management as mm
from comfy_api.latest import io
from filmcomp import grain


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)


def picture(n, h, w, lo=0.2, hi=0.8):
    """A smooth picture with flat areas from lo to hi, the same in picture units at any size."""
    yy = (torch.arange(h).float() + 0.5) / h
    xx = (torch.arange(w).float() + 0.5) / w
    f = 0.5 + 0.5 * torch.sin(2 * math.pi * 1.5 * xx)[None] * torch.cos(2 * math.pi * yy)[:, None]
    return (lo + (hi - lo) * f).view(1, h, w, 1).expand(n, h, w, 3)


def noise(n, h, w, sd, seed, sigma):
    """Fresh grain every frame: blurred gaussian noise, partly shared by R, G and B, std sd."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n * 3, 1, h, w, generator=g)
    r = 3
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1).float() / sigma) ** 2)
    k = k / k.sum()
    z = F.conv2d(F.pad(z, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    z = F.conv2d(F.pad(z, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    z = z.view(n, 3, h, w).permute(0, 2, 3, 1)
    z = 0.6 * z.mean(-1, keepdim=True) + 0.4 * z
    return z / z.std() * sd


def film(n, h, w, sigma=0.6):
    return (picture(n, h, w) + noise(n, h, w, 4 / 255, 1, sigma)).clamp(0, 1)


def render(n, h, w, lo=0.2, hi=0.8):
    """A clean render with a faint noise of its own, as generated video has."""
    return (picture(n, h, w, lo, hi) + noise(n, h, w, 0.6 / 255, 99, 0.3)).clamp(0, 1)


def run(film, render, region=None, **kw):
    args = dict(auto_detect=False, feather=10.0, strength=1.0, dark_gain=1.0, mid_gain=1.0, bright_gain=1.0,
                dark_level=85, mid_level=130, bright_level=170, fine=1.0, medium=1.0, coarse=1.0,
                match=grain.MATCH[0], channel_link=-1.0, smoothing=5, edge_grain=True, measure_ring=200, seed=0)
    args.update(kw)
    io.NodeOutput.reset_mock()
    grain.FilmGrainMatch.execute(film, render, region=region, **args)
    return io.NodeOutput.call_args.args[0], io.NodeOutput.call_args.args[1]


def tones(report):
    """{tone: (film, output)} from the report's brightness grain lines."""
    return {m[1]: (float(m[2]), float(m[3])) for m in re.finditer(r"(darks|mid-tones|highlights)\s+film ([\d.]+)\s+output ([\d.]+)", report)}


def autocorr(x, lag):
    """Horizontal autocorrelation of the grain that changes between frames, at this lag in pixels."""
    d = (x[1:] - x[:-1]).mean(-1)
    d = d - d.mean()
    return float((d[..., :-lag] * d[..., lag:]).mean() / (d * d).mean())


def test_dark_render_keeps_its_black_level():
    """Grain clipped at black lifts it. A render darker than anything measurable used to get 4x the grain too."""
    r = render(8, 96, 128, 0.0, 0.02)
    out, _ = run(film(8, 96, 128), r)
    dark = r[0, ..., 0] <= torch.quantile(r[0, ..., 0], 0.1)
    lift = float(out[:, dark].mean() - r[:, dark].mean()) * 255
    assert abs(lift) < 0.05
    assert float((out - r).std()) * 255 < 1.5   # 3 std fits above black: at most 5/3 for these 0-5 pixels


def test_mid_tones_keep_their_grain_strength():
    """The headroom limit only touches pixels near black or white: mid-tones get the film's grain."""
    out, report = run(film(8, 96, 128), render(8, 96, 128, 0.3, 0.7))
    for name, (f, output) in tones(report).items():
        assert output == pytest.approx(f, rel=0.2), name


def test_long_render_gets_grain_on_every_frame():
    r = render(40, 96, 128)
    out, report = run(film(24, 96, 128), r)
    assert out.shape[0] == 40
    added = (out - r).std((1, 2, 3))
    assert float(added[24:].mean()) == pytest.approx(float(added[:24].mean()), rel=0.1)
    assert float(added.min()) > 0.5 * float(added.mean())
    assert "WARNING" not in report and "back and forth" in report


def test_film_frames_run_back_and_forth_past_its_end():
    f = torch.arange(5).float().view(5, 1, 1, 1).expand(5, 32, 32, 3) / 255
    m = grain._Matcher(f, torch.zeros(13, 32, 32, 3), None, 10.0, 200, 0.0)
    assert [round(float(m.film_frame(t).mean())) for t in range(13)] == [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4]


def test_one_film_frame_has_no_moving_grain_to_match():
    out, report = run(film(1, 64, 64), render(6, 64, 64))
    assert out.shape[0] == 6
    assert report.startswith("WARNING: moving grain is measured between frames")


def test_larger_render_gets_grain_twice_the_size():
    """A render at twice the film's size gets grain twice as large in pixels, as strong once shrunk back."""
    f = film(12, 96, 128, sigma=1.0)
    r1, r2 = render(12, 96, 128), render(12, 192, 256)
    same, _ = run(f, r1)
    big, report = run(f, r2)
    assert big.shape == r2.shape
    a1, a2 = same - r1, big - r2
    assert autocorr(a2, 2) == pytest.approx(autocorr(a1, 1), abs=0.05)
    assert autocorr(a2, 4) == pytest.approx(autocorr(a1, 2), abs=0.08)
    shrunk = F.interpolate(a2.permute(0, 3, 1, 2), size=(96, 128), mode="bicubic", antialias=True)
    assert float(shrunk.std()) == pytest.approx(float(a1.std()), rel=0.15)
    assert "matched at the smaller scale" in report


def test_smaller_render_matches_the_film_at_its_own_scale():
    out, report = run(film(12, 192, 256), render(12, 96, 128))
    assert out.shape == (12, 96, 128, 3)
    t = tones(report)
    assert len(t) == 3
    for name, (f, output) in t.items():
        assert output == pytest.approx(f, rel=0.15), name


@pytest.mark.parametrize("film_size, render_size", [((96, 128), (80, 128)), ((128, 96), (96, 128)),
                                                     ((108, 256), (96, 128))])
def test_film_of_another_shape_is_only_measured(film_size, render_size):
    """Letterboxed, portrait or wider film: the full-frame insert is all render, with grain."""
    r = render(6, *render_size)
    out, report = run(film(6, *film_size), r)
    assert out.shape == r.shape
    assert float((out - r).std()) * 255 > 1


def test_region_still_needs_a_film_of_the_render_size():
    region = torch.zeros(1, 192, 256)
    region[:, 40:120, 60:200] = 1
    with pytest.raises(ValueError, match="film is 128x96 but render is 256x192"):
        run(film(4, 96, 128), render(4, 192, 256), region=region)


def test_region_still_stops_at_the_film_end():
    region = torch.zeros(1, 96, 128)
    region[:, 30:70, 40:90] = 1
    out, report = run(film(6, 96, 128), render(9, 96, 128), region=region)
    assert out.shape[0] == 6
    assert report.startswith("WARNING: render has 9 frames but film only 6")


def test_a_full_frame_render_smaller_than_the_feather_runs():
    out, report = run(film(6, 96, 96), render(8, 32, 32), auto_detect=True)
    assert out.shape == (8, 32, 32, 3)


def test_grain_reuses_calibration_until_region_or_settings_change(monkeypatch):
    f, r = film(6, 192, 256), render(6, 192, 256)
    region = torch.zeros(1, 192, 256)
    region[:, 40:-40, 40:-40] = 1
    first, report = run(f, r, region, auto_detect="Automatic")
    ui = io.NodeOutput.call_args.kwargs["ui"]
    assert "filmcomp_detected" in ui, report
    controls = dict(ui["filmcomp_detected"][0], measurement_state=ui["filmcomp_measurement"][0]["state"])
    assert controls["auto_detect"] == "Automatic"
    original = grain._detect
    monkeypatch.setattr(grain, "_detect", lambda *a, **kw: pytest.fail("unexpected recalibration"))
    replay, report = run(f, r, region.clone(), **controls)
    assert torch.equal(replay, first) and "Reusing" in report
    region[0, 80, 80] = 0
    _, report = run(f, r, region, **dict(controls, auto_detect="Manual", seed=5, mid_gain=0.78))
    assert "Inputs changed since measurement (region, seed)" in report and "Adjusted" in report
    assert "filmcomp_detected" not in io.NodeOutput.call_args.kwargs["ui"]
    monkeypatch.setattr(grain, "_detect", original)
    run(f, r, region, **controls)
    assert io.NodeOutput.call_args.kwargs["ui"]["filmcomp_detected"][0]["auto_detect"] == "Automatic"


@pytest.mark.parametrize("choice", [True, "Measure once", "Automatic"])
def test_one_film_frame_in_moving_mode_skips_auto_detect(choice):
    out, report = run(film(1, 96, 128), render(8, 96, 128), auto_detect=choice)
    assert out.shape[0] == 8
    assert "widen measure_ring" not in report
    ui = io.NodeOutput.call_args.kwargs["ui"]
    assert "filmcomp_detected" not in ui
    assert ui["filmcomp_measurement"][0]["failed"]


@pytest.mark.parametrize("size, auto", [((64, 96), False), ((96, 128), False), ((160, 240), False),
                                        ((96, 128), True)])
def test_small_frames_get_the_films_moving_grain(size, auto):
    """On small frames the picture's own detail fills the medium and coarse sizes, and measured on top of it the added
    grain read as almost none, so it was scaled up: a 96x128 render got 7.9 for the film's 4.0 (#73)."""
    r = render(12, *size)
    out, _ = run(film(12, *size), r, auto_detect=auto)
    a = out - r
    moving = float((a[1:] - a[:-1]).std()) / math.sqrt(2) * 255
    assert moving == pytest.approx(math.sqrt(4.0 ** 2 - 0.6 ** 2), rel=0.1)   # the film's, less the render's own


@pytest.mark.parametrize("size, auto, region", [((160, 240), False, False), ((240, 320), False, False),
                                                ((240, 320), True, False), ((240, 320), False, True)])
def test_frames_from_160_px_get_the_films_grain_per_frame(size, auto, region):
    """Grain per frame from 160x240 up, and in a 64x96 region of a larger frame: the film's grain, no warning."""
    reg = None
    if region:
        reg = torch.zeros(1, *size)
        reg[:, 88:152, 112:208] = 1
    r = render(12, *size)
    out, report = run(film(12, *size), r, region=reg, match=grain.MATCH[1], auto_detect=auto)
    a = (out - r)[:, 98:142, 122:198] if region else out - r   # inside the region's feathered edge
    assert float(a.std()) * 255 == pytest.approx(math.sqrt(4.0 ** 2 - 0.6 ** 2), rel=0.1)
    assert "WARNING" not in report


@pytest.mark.parametrize("film_size, render_size, lo, hi, measured", [
    ((96, 128), (96, 128), 0.3, 0.6, "the render is measured at 128x96, under 160 pixels"),   # another tone range
    ((480, 640), (96, 128), 0.25, 0.75,                                   # a larger film, resized to the render
     "the film is measured at 128x96, resized down 5 times, under 274 pixels"),
    ((480, 640), (128, 160), 0.25, 0.75, "the film is measured at 160x120, resized down 4 times, under 254 pixels"),
    ((640, 640), (160, 160), 0.3, 0.6, "the film is measured at 160x160, resized down 4 times, under 254 pixels"),
    ((640, 640), (192, 192), 0.3, 0.6, "the film is measured at 192x192, resized down 3.3 times, under 239 pixels"),
    ((240, 240), (160, 160), 0.3, 0.6, "the film is measured at 160x160, resized down 1.5 times, under 183 pixels"),
    ((64, 96), (64, 96), 0.2, 0.8, "the render is measured at 96x64, under 160 pixels"),
    ((56, 80), (56, 80), 0.2, 0.8, "the render is measured at 80x56, under 160 pixels"),
    ((72, 108), (72, 108), 0.2, 0.8, "the render is measured at 108x72, under 160 pixels"),
    ((80, 112), (80, 112), 0.2, 0.8, "the render is measured at 112x80, under 160 pixels"),
    ((64, 96), (64, 96), 0.25, 0.75, "the render is measured at 96x64, under 160 pixels"),
    ((64, 96), (192, 256), 0.2, 0.8, "the film is measured at 96x64, under 160 pixels"),     # the render at 96x72
    ((64, 96), (96, 96), 0.2, 0.8, "the film is measured at 96x64, under 160 pixels"),       # a square render
    ((64, 128), (192, 256), 0.2, 0.8, "the film is measured at 128x64, under 160 pixels"),
    ((80, 160), (240, 320), 0.2, 0.8, "the film is measured at 160x80, under 160 pixels")])
def test_very_small_frames_warn_that_grain_per_frame_cant_be_measured(film_size, render_size, lo, hi, measured):
    """Under 160 pixels on the short side the picture's smooth shading fills the medium and coarse sizes in the flat
    pixels, so a single frame can't tell grain from picture: grain per frame added 6.8 to 14.5 for the film's 4.0 in
    these cases (#86), the film's size counting as much as the render's. Moving grain is measured between frames, where
    the picture cancels."""
    r = render(6, *render_size, lo, hi)
    _, report = run(film(6, *film_size), r, match=grain.MATCH[1])
    first = report.splitlines()[0]
    assert first.startswith("WARNING: grain per frame can't be measured well here: %s" % measured)
    assert first.endswith("Set match to moving grain, which is measured between frames.")
    _, report = run(film(6, *film_size), r)
    assert "WARNING" not in report


def test_a_region_in_a_very_small_frame_warns_about_the_area_measured():
    region = torch.zeros(1, 64, 96)
    region[:, 20:44, 30:66] = 1
    _, report = run(film(12, 64, 96), render(12, 64, 96), region=region, match=grain.MATCH[1])
    assert report.startswith("WARNING: grain per frame can't be measured well here: the area around the region is "
                             "measured at 96x64")


def test_one_very_small_frame_warns_without_suggesting_moving_grain():
    _, report = run(film(1, 64, 96), render(1, 64, 96), match=grain.MATCH[1])
    assert report.startswith("WARNING: grain per frame can't be measured well here: the render is measured at 96x64")
    assert "moving grain, which" not in report


def test_report_percentage_follows_the_numbers_shown():
    """The percentage used to come from the unrounded values: film 2.38, output 2.39 read (+0%) in one run and (+1%)
    in another (#86)."""
    a = grain._tone_line("darks", 2.3834, 2.3866)   # +0.13% unrounded
    b = grain._tone_line("darks", 2.3751, 2.3949)   # +0.83% unrounded
    assert a == b == "  darks      film 2.38  output 2.39  (+0%)"
    assert grain._tone_line("mid-tones", 2.37, 2.36) == "  mid-tones  film 2.37  output 2.36  (+0%)"   # not (-0%)
    assert tones(a) == {"darks": (2.38, 2.39)}
    # a film with no grain in this tone at 2 decimals: the numbers, with no percentage (and no division by zero)
    assert grain._tone_line("highlights", 0.004, 0.31) == "  highlights film 0.00  output 0.31"
    assert grain._tone_line("darks", 2.0, float("nan")) == "  darks      film 2.00  output nan"


def test_film_of_the_render_long_edge_is_not_resampled():
    """Same long edge, another shape: the film is already at the render's scale and is measured as it is."""
    f = film(3, 96, 128)
    m = grain._Matcher(f, render(3, 72, 128), None, 10.0, 200, 0.0)
    assert m._film_taps is None and not m.scaled
    assert torch.equal(m.film_frame(1), f[1].permute(2, 0, 1) * 255)
    # only the side that changes size is resampled
    m = grain._Matcher(film(3, 16, 256), render(3, 16, 128), None, 10.0, 200, 0.0)
    assert m._film_taps[0] is None and m._film_taps[1] is not None
    assert m.film_frame(1).shape == (3, 16, 128)
