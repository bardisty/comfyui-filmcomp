"""Profiles preserve reference statistics across shots, files and process boundaries."""
import copy
import json

import pytest
import torch

from filmcomp import look, optics, profile, profile_io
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
    assert SaveFilmProfile.execute(p, "Summer 1959")[0].endswith("Summer 1959_2.json")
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


def test_profile_scales_and_preserves_alpha_and_mask():
    p, _ = AnalyzeFilm.execute(scan(4, 160, 384))
    assert [s["edge"] for s in p["grain"]] == [384, 192]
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


@pytest.mark.parametrize("name", ["", "../other", "dir/file", r"dir\file", "C:other", "con", "file.png"])
def test_names_stay_inside_profile_directory(name):
    p, _ = AnalyzeFilm.execute(ramp(), "off")
    with pytest.raises(ValueError):
        SaveFilmProfile.execute(p, name)
    with pytest.raises(ValueError):
        LoadFilmProfile.execute(name + ".json")
