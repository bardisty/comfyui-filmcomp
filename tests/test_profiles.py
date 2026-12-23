"""Profiles preserve reference statistics across shots, files and process boundaries."""
import copy
import json
import re

import av
import cv2
import numpy as np
import pytest
import torch

from filmcomp import look, optics, profile, profile_io, proxy
from filmcomp.check import CheckShot
from filmcomp.finish import FinishShot
from filmcomp.profile import AnalyzeFilm, ApplyFilmProfile
from filmcomp.profile_io import LoadFilmProfile, SaveFilmProfile


@pytest.fixture(autouse=True)
def runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(profile.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(profile.io, "NodeOutput", lambda *args, **kw: args)
    monkeypatch.setattr(profile_io.folder_paths, "get_output_directory", lambda: str(tmp_path))


def ramp(n=2, h=64, w=96):
    return torch.linspace(0.02, 0.98, w).view(1, 1, w, 1).expand(n, h, w, 3).clone()


def scan(n=6, h=128, w=192):
    rng = torch.Generator().manual_seed(123)
    base = torch.tensor([0.18, 0.5, 0.82]).repeat_interleave(w // 3).view(1, 1, w, 1)
    sigma = torch.tensor([2., 3., 4.]).repeat_interleave(w // 3).view(1, 1, w, 1)
    z = torch.randn(n, h, w, 1, generator=rng) + 0.3 * torch.randn(n, h, w, 3, generator=rng)
    return base + z * sigma / 255


def grain_only(images, p, seed=17):
    return ApplyFilmProfile.execute(images, p, tone_strength=0, color_strength=0, optics_strength=0, seed=seed)[0]


def test_profile_is_portable_and_repeatable(tmp_path, monkeypatch):
    film = scan()
    p, report = AnalyzeFilm.execute(film)
    assert "moving" in report and p["frames"] == 6
    encoded = json.dumps(p, allow_nan=False)
    assert len(encoded) < 100_000
    before = ramp(3, 80, 100)
    output, notes = ApplyFilmProfile.execute(before, p, seed=5)
    path, = SaveFilmProfile.execute(p, "Summer 1959")
    assert path == "filmcomp_profiles/Summer 1959.json"
    assert json.loads((tmp_path / path).read_text()) == p
    assert SaveFilmProfile.execute(p, "Summer 1959")[0] == path                 # the same measurements, the same file
    other = dict(p, frames=p["frames"] + 1)
    for _ in range(2):                                                         # a taken name gets a number, once
        assert SaveFilmProfile.execute(other, "Summer 1959")[0].endswith("Summer 1959_2.json")
    assert profile_io._files() == ["Summer 1959.json", "Summer 1959_2.json"]
    film.zero_()
    loaded, _ = LoadFilmProfile.execute("Summer 1959.json")
    monkeypatch.setattr(profile.profile_grain, "measure_scales", lambda *_: pytest.fail("remeasured the film"))
    actual, info = ApplyFilmProfile.execute(before, loaded, seed=5)
    assert torch.equal(output, actual) and notes == info
    assert json.dumps(p) == encoded and torch.equal(before, ramp(3, 80, 100))


def test_tone_is_fitted_per_shot_and_matches_direct_grade():
    film = ramp(1) * 0.78 + 0.08
    p, _ = AnalyzeFilm.execute(film, "off")
    for images in [ramp(4, 40, 100), ramp(1, 72, 96) * 0.7 + 0.15]:
        result, _ = ApplyFilmProfile.execute(images, p, color_strength=0, optics_strength=0)
        direct, _ = look.MatchFilmLook.execute(images, film, True, 1., 0.)
        torch.testing.assert_close(result, direct)
        assert result.shape == images.shape


def test_color_preserves_luma_and_moves_cast_toward_film():
    render = ramp(3, 80, 192)
    film = render + torch.tensor([-0.01, 0., 0.02])
    p, _ = AnalyzeFilm.execute(film, "off")
    result, info = ApplyFilmProfile.execute(render, p, tone_strength=0, color_strength=1, optics_strength=0)
    assert "Color" in info and (result - film).abs().mean() < 0.3 * (render - film).abs().mean()
    torch.testing.assert_close(look._luma(result), look._luma(render), atol=1e-6, rtol=0)


def version_1(film):
    """A profile as 0.10.0 saved it: no colors, and the lengths of the deviations from each tone band's median by hue."""
    p, _ = AnalyzeFilm.execute(film, "off")
    sample = look._sample(film).clamp(0, 1)
    rgb = sample.reshape(-1, 3)[::7]
    y = look._luma(rgb).clamp(0, 1)
    bands, total = look._hue_bands(rgb, y, look._fill_bands(*look._chroma_bands(rgb, y)))
    hues = []
    for band in bands:
        count = round(2048 * len(band) / total)
        hues.append([round(v, 6) for v in band[torch.linspace(0, len(band) - 1, count).round().long()].tolist()]
                    if count else [])
    color = {k: p["color"][k] for k in ("cast", "valid", "spread", "floor")}
    return {**p, "version": 1, "color": {**color, "hues": hues}}


def wall(share, seed):
    """Gray from dark to light, with the same red over `share` of the width."""
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(0.2, 0.8, 96)[None, :, None, None].expand(4, 96, 128, 3) + 0
    red = torch.tensor([30.0, -8.0, -8.0]) / 255
    x[:, :, :round(share * 128)] += red - look._luma(red)
    return (x + 0.01 * torch.randn(x.shape, generator=g)).clamp(0, 1)


def color_only(images, p):
    return ApplyFilmProfile.execute(images, p, tone_strength=0, color_strength=1, optics_strength=0)


def test_a_profile_matches_color_as_the_film_itself_does():
    film, render = wall(0.2, 1), wall(0.6, 2)
    p, _ = AnalyzeFilm.execute(film, "off")
    out, _ = color_only(render, json.loads(json.dumps(p)))
    direct = look.MatchFilmLook.execute(render, film, False, 1., 0., False, 1.)[0]
    assert (out - direct).abs().max() * 255 < 0.5
    assert (out - render).abs().mean() * 255 < 0.5       # both show the same red wall, so there is nothing to correct


def test_a_version_1_profile_still_loads_and_matches_the_medians(tmp_path):
    film, render = wall(0.2, 1), wall(0.6, 2)
    path = tmp_path / SaveFilmProfile.execute(version_1(film), "old")[0]
    assert "colors" not in json.loads(path.read_text())["color"]
    p, report = LoadFilmProfile.execute("old.json")
    assert "Analyze the reference again" in report
    out, info = color_only(render, p)
    assert "cast limited" in info and (out - render).abs().mean() * 255 > 3       # what 0.10.0 did
    new, _ = AnalyzeFilm.execute(film, "off")
    SaveFilmProfile.execute(new, "new")
    assert "Analyze the reference again" not in LoadFilmProfile.execute("new.json")[1]


@pytest.mark.parametrize("change", [
    lambda c: c.pop("colors"), lambda c: c.pop("tones"), lambda c: c["colors"].pop(),
    lambda c: c["colors"][3][0].append(1), lambda c: c["colors"][3][0].__setitem__(0, 0.5),
    lambda c: c["colors"][3][0].__setitem__(0, 9999), lambda c: c["colors"].__setitem__(3, [[], []]),
    lambda c: c["colors"].__setitem__(3, [[0] * 2000] * 2), lambda c: c["tones"].__setitem__(0, 2),
])
def test_damaged_colors_are_refused(change):
    p, _ = AnalyzeFilm.execute(wall(0.3, 1), "off")
    profile_io.validate(p)
    change(p["color"])
    with pytest.raises(ValueError, match="color"):
        profile_io.validate(p)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("share", [0.3, 0.5, 0.7])
def test_a_saved_profile_reads_the_same_overall_saturation_as_the_film(share, version):
    # A version 1 profile, from 0.10.0, reads around the medians. At 50% those sit on the gray or the red by chance, and
    # with this pair of clips on the same thing.
    def patches(seed, chroma):
        g = torch.Generator().manual_seed(seed)
        red = (torch.rand(4, 24, 32, 1, generator=g) < share).float().repeat_interleave(4, 1).repeat_interleave(4, 2)
        grain = 0.01 * torch.randn(4, 96, 128, 3, generator=g)
        d = torch.tensor([1., 0., 0.]) - look.LUMA[0]
        return (0.3 + 0.4 * torch.rand(4, 24, 32, 1, generator=g).repeat_interleave(4, 1).repeat_interleave(4, 2)
                + chroma * red * d / d.norm() + grain - look._luma(grain)[..., None])

    def overall(report):
        return float(re.search(r"saturation x([\d.]+)", report).group(1))

    film, render = patches(1, 0.105), patches(2, 0.15)
    p = version_1(film) if version == 1 else AnalyzeFilm.execute(film, "off")[0]
    assert p["version"] == version
    report = ApplyFilmProfile.execute(render, json.loads(json.dumps(p)), tone_strength=0, color_strength=1,
                                      optics_strength=0)[1]
    assert overall(report) == pytest.approx(0.7, abs=0.04)
    direct = look.MatchFilmLook.execute(render, film, False, 1., 0., False, 1.)[1]
    if version == 2:
        assert overall(report) == pytest.approx(overall(direct), abs=0.02)


def test_only_missing_optics_are_applied(monkeypatch):
    values = (0.5, -0.4, 2., 0.05, 0.08, 1.4)
    monkeypatch.setattr(optics, "_measure", lambda *args: values)
    p, _ = AnalyzeFilm.execute(ramp(), "off")
    render = torch.rand_like(ramp())
    args = dict(tone_strength=0, color_strength=0, grain_strength=0)
    assert torch.equal(ApplyFilmProfile.execute(render, p, **args)[0], render)
    source = (0., 0., None, 0.01, 0.09, 0.3)
    monkeypatch.setattr(optics, "_measure", lambda *args: source)
    out, report = ApplyFilmProfile.execute(render, p, **args)
    assert "red shift" in report and "softness" in report and "chroma softness" in report
    direct, _ = optics.MatchFilmOptics.execute(render, 1., False, *optics._corrections(source, values, 1.))
    torch.testing.assert_close(out, direct)
    assert not torch.equal(out, render)


def test_grain_is_correlated_deterministic_and_discounts_existing_noise():
    film = scan()
    p, _ = AnalyzeFilm.execute(film)
    assert p["grain"][0]["correlation"][0][1] > 0.8
    assert torch.equal(grain_only(film, p), film)
    render = torch.full_like(film, 0.5)
    x = grain_only(render, p)
    assert torch.equal(x, grain_only(render, p))
    assert not torch.equal(x, grain_only(render, p, 18))
    noise = (x - render).reshape(-1, 3)
    assert 1.5 < float(noise.std() * 255) < 5
    assert torch.corrcoef(noise.T)[0, 1] > 0.8
    assert not torch.equal(x[0], x[1])


def test_grain_follows_each_tone_even_when_shadows_are_smoother():
    film = scan()
    p, _ = AnalyzeFilm.execute(film)
    clean = film.mean((0, 1, 3), keepdim=True).expand_as(film)
    out = grain_only(clean, p)
    # Different noise on each third of the frame. Check both absolute strength
    # and how much remains after analyzing the synthesized grain again.
    for part, amount in zip((out - clean).chunk(3, dim=2), [2, 3, 4]):
        assert float(part.std() * 255) == pytest.approx(amount, rel=0.1)
    result, _ = AnalyzeFilm.execute(out)
    for reference, measured in zip(p["grain"][0]["levels"], result["grain"][0]["levels"]):
        assert torch.tensor(measured).mean().item() == pytest.approx(torch.tensor(reference).mean().item(), rel=0.1)


@pytest.mark.parametrize("count,period", [(5, 5), (55, 5), (85, 4), (37, 5), (30, 4)])
def test_moving_grain_survives_frame_rate_conversion(count, period):
    # 24 -> 30 and 18 -> 24 fps. At lengths 37 and 30 every regular sample lands on a repeat.
    source = torch.arange(count) * (period - 1) // period
    clean = scan(int(source[-1]) + 1, 64, 144)
    repeated = clean[source]
    if count in (55, 85):
        # Re-encoding can change a few blocks in an otherwise repeated frame.
        repeated[1::period, :8] += 1 / 255
    p, _ = AnalyzeFilm.execute(clean)
    converted, _ = AnalyzeFilm.execute(repeated)
    assert converted["grain"]
    expected = torch.tensor(p["grain"][0]["levels"]).mean(2)
    measured = torch.tensor(converted["grain"][0]["levels"]).mean(2)
    torch.testing.assert_close(measured, expected, rtol=0.1, atol=0.02)


def test_a_frozen_reference_has_no_moving_grain():
    frozen = scan(1).expand(16, -1, -1, -1)
    p, report = AnalyzeFilm.execute(frozen)
    assert not p["grain"] and "No usable grain" in report
    assert AnalyzeFilm.execute(frozen, "per frame")[0]["grain"]
    assert "Possible frozen grain" in CheckShot.execute(frozen)[1]


def test_faint_moving_grain_is_not_mistaken_for_repeated_frames():
    frames = scan(16, 64, 144)
    # Even the highlights change by much less than a quarter of one 8-bit level.
    faint = 0.5 + (frames - 0.5) * 0.025
    p, _ = AnalyzeFilm.execute(faint)
    fine = torch.tensor(p["grain"][0]["levels"][1])[0].mean()
    assert 0.04 < fine < 0.09


def fine_grain(p):
    return torch.tensor(p["grain"][0]["levels"])[:, 0].mean(1)


@pytest.mark.parametrize("width", [360, 256])
def test_fractional_resize_does_not_create_a_grain_deficit(width):
    # Compare a grainy scan to its own Lanczos resize at 15/16 and 2/3. Limit the
    # highest frequencies before decimating so the smaller copy has no aliased noise.
    frames = [cv2.GaussianBlur(x.numpy(), (5, 5), 0.75) for x in scan(5, 192, 384)]
    large = torch.from_numpy(np.stack(frames))
    small = torch.from_numpy(np.stack([cv2.resize(x, (width, width // 2), interpolation=cv2.INTER_LANCZOS4)
                                       for x in frames]))
    for shot, reference in [(large, small), (small, large)]:
        report = CheckShot.execute(shot, reference=reference)[1]
        assert "Moving grain" in report and "grain than the reference" not in report
    result, _ = FinishShot.execute(large, reference=small, tone=False, color=False, optics=False, motion_blur=False)
    before, _ = AnalyzeFilm.execute(large)
    after, _ = AnalyzeFilm.execute(result)
    torch.testing.assert_close(fine_grain(after), fine_grain(before), rtol=0.1, atol=0.02)


@pytest.mark.parametrize("width", [360, 256])
def test_working_resolution_matches_the_full_size_profile_in_both_directions(width):
    large = scan(5, 192, 384)
    frames = [av.VideoFrame.from_ndarray((x.numpy() * 65535).astype("<u2"), format="rgb48le") for x in large]
    small = torch.from_numpy(np.stack([proxy._rgb(f, (width, width // 2)) for f in frames])).float() / 65535
    for shot, reference in [(large, small), (small, large)]:
        report = CheckShot.execute(shot, reference=reference)[1]
        assert "Moving grain" in report and "grain than the reference" not in report
        p, _ = AnalyzeFilm.execute(reference)
        result, _ = FinishShot.execute(shot, reference=reference, tone=False, color=False, optics=False,
                                       motion_blur=False, seed=17)
        torch.testing.assert_close(result, grain_only(shot, p))
        before, _ = AnalyzeFilm.execute(shot)
        after, _ = AnalyzeFilm.execute(result)
        torch.testing.assert_close(fine_grain(after), fine_grain(before), rtol=0.05, atol=0.02)


def test_profile_scales_and_preserves_alpha_and_mask():
    p, _ = AnalyzeFilm.execute(scan(4, 160, 384))
    assert [s["edge"] for s in p["grain"]] == [384, 382, 192]
    for h, w in [(96, 144), (144, 256), (200, 448)]:
        images = torch.cat((ramp(2, h, w), torch.rand(2, h, w, 1)), dim=-1)
        mask = torch.zeros(1, h // 2, w // 2)
        mask[..., w // 4:] = 1
        full = grain_only(images, p)
        result, _ = ApplyFilmProfile.execute(images, p, tone_strength=0, color_strength=0, optics_strength=0,
                                             seed=17, strength=0.5, mask=mask)
        assert torch.equal(result[..., 3], images[..., 3])
        assert torch.equal(result[:, :, :w//2-1], images[:, :, :w//2-1])
        assert not torch.equal(result[:, :, -20:], images[:, :, -20:])
        torch.testing.assert_close(result[:, :, -20:], (images[:, :, -20:] + full[:, :, -20:]) / 2)
        assert torch.isfinite(result).all() and 0 <= result.min() <= result.max() <= 1


def test_flat_reference_and_bypass():
    p, report = AnalyzeFilm.execute(torch.full((1, 32, 32, 3), 0.5))
    assert p["grain_mode"] == "per frame" and not p["grain"] and "WARNING" in report
    src = ramp(4)
    assert ApplyFilmProfile.execute(src, p, strength=0)[0] is src
    assert torch.equal(ApplyFilmProfile.execute(src, p, color_strength=0)[0], src)
    with pytest.raises(ValueError, match="mask has"):
        ApplyFilmProfile.execute(src, p, mask=torch.ones(2, 64, 96))


def test_load_checks_contents_and_invalidates_cache(tmp_path):
    p, _ = AnalyzeFilm.execute(scan(3))
    filename = "profile.json"
    path = tmp_path / SaveFilmProfile.execute(p, "profile")[0]
    initial = LoadFilmProfile.fingerprint_inputs(filename)
    for key, value in [("version", 456), ("tone", [0, 0.2, float("nan"), 1]), ("optics", {}), ("color", []),
                       ("grain", [{}]), ("grain_mode", "unknown")]:
        path.write_text(json.dumps({**p, key: value}))
        assert initial != LoadFilmProfile.fingerprint_inputs(filename)
        with pytest.raises(ValueError, match="profile"):
            LoadFilmProfile.execute(filename)
    broken = copy.deepcopy(p)
    broken["grain"][0]["correlation"] = [[1, 1, 1], [1, 1, -1], [1, -1, 1]]
    with pytest.raises(ValueError, match="correlation"):
        ApplyFilmProfile.execute(ramp(), broken)
    path.write_text("{")
    with pytest.raises(ValueError, match="valid FilmComp JSON"):
        LoadFilmProfile.execute(filename)
    path.write_bytes(b" " * (profile_io.MAX_BYTES + 1))
    with pytest.raises(ValueError, match="size limit"):
        LoadFilmProfile.execute(filename)


def test_profile_menu_distinguishes_an_empty_folder_from_an_invalid_one(tmp_path):
    LoadFilmProfile.define_schema()
    assert profile_io.io.Combo.Input.call_args.kwargs["options"] == [profile_io.EMPTY]
    (tmp_path / profile_io.FOLDER).touch()
    LoadFilmProfile.define_schema()
    assert profile_io.io.Combo.Input.call_args.kwargs["options"] == [profile_io.UNAVAILABLE]


@pytest.mark.parametrize("error", [ValueError("linked folder"), PermissionError("denied")])
def test_bad_profile_folder_does_not_break_node_registration(monkeypatch, error):
    def unavailable():
        raise error

    monkeypatch.setattr(profile_io, "_directory", unavailable)
    LoadFilmProfile.define_schema()
    assert profile_io.io.Combo.Input.call_args.kwargs["options"] == [profile_io.UNAVAILABLE]
    with pytest.raises(ValueError, match="regular folder"):
        LoadFilmProfile.execute(profile_io.UNAVAILABLE)
    with pytest.raises(type(error), match=str(error)):
        LoadFilmProfile.execute("existing.json")
    with pytest.raises(type(error), match=str(error)):
        SaveFilmProfile.execute(AnalyzeFilm.execute(ramp(), "off")[0], "film")


@pytest.mark.parametrize("name", ["", "../other", "dir/file", r"dir\file", "C:other", "con", "file.png"])
def test_names_stay_inside_profile_directory(name):
    p, _ = AnalyzeFilm.execute(ramp(), "off")
    with pytest.raises(ValueError):
        SaveFilmProfile.execute(p, name)
    with pytest.raises(ValueError):
        LoadFilmProfile.execute(name + ".json")
