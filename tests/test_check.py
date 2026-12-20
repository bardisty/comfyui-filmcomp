"""Known changes to a shot should trigger specific, actionable warnings without changing a frame."""
import copy

import cv2
import numpy as np
import pytest
import torch

from filmcomp import check
from filmcomp.check import CheckShot
from filmcomp.profile import AnalyzeFilm


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setattr(check.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))

    def output(*args, ui):
        assert ui == {"text": (args[1],)}
        if len(args) == 3:
            assert args[2] == args[1].startswith("WARNING")
        return args

    monkeypatch.setattr(check.io, "NodeOutput", output)


def chart(sigma=0, noise=0, n=4, seed=37):
    x = np.full((160, 224), 0.25, np.float32)
    for j in range(20, 130, 40):
        for i in range(20, 195, 40):
            x[j:j + 20, i:i + 20] = 0.82
    if sigma:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    rng = torch.Generator().manual_seed(seed)
    return torch.from_numpy(x)[None, ..., None] + noise / 255 * torch.randn(n, *x.shape, 3, generator=rng)


def test_passthrough_preserves_rgb_alpha_and_inputs():
    rgb = chart(noise=3)
    rgba = torch.cat([rgb, torch.rand_like(rgb[..., :1])], -1)
    ref = chart(noise=3, n=5, seed=89)
    before, scan = rgba.clone(), ref.clone()
    out, report, warned = CheckShot.execute(rgba, reference=ref)
    assert out is rgba and torch.equal(before, rgba) and torch.equal(scan, ref)
    assert not warned and "Edge softness" in report and "Moving grain" in report
    assert "No obvious cuts" in report
    assert CheckShot.execute(rgb, reference=ref)[1] == report


def test_direction_of_sharpness_and_grain_comparison_and_reusable_profile():
    raw, reference = chart(), chart(sigma=1.6, noise=4, n=6)
    _, report, warned = CheckShot.execute(raw, reference=reference)
    assert warned and "Sharper than" in report and "Less grain" in report
    assert "enabling optics" in report and "enabling grain" in report
    reverse = CheckShot.execute(reference, reference=raw)[1]
    assert "Softer than" in reverse and "More grain" in reverse
    p, _ = AnalyzeFilm.execute(reference)
    saved = copy.deepcopy(p)
    reused = CheckShot.execute(raw, profile=p)[1]
    assert "Shot vs film profile" in reused and p == saved
    assert [s for s in reused.splitlines() if s.startswith("WARNING")] == [
        s for s in report.splitlines() if s.startswith("WARNING")
    ]


def test_downscaling_a_profile_does_not_make_a_perfect_edge_look_soft():
    still = chart(n=1)
    large = still.repeat_interleave(4, 1).repeat_interleave(4, 2)
    profile, _ = AnalyzeFilm.execute(large, grain_mode="off")
    _, report, warned = CheckShot.execute(still, profile=profile)
    assert not warned and "0.40 px vs 0.40 px" in report


def test_unknown_targets_and_stills_do_not_invent_comparisons():
    images = chart(noise=3)
    single = images[:1]
    assert "Connect a reference" in CheckShot.execute(images)[1]
    still = CheckShot.execute(single, reference=images)[1]
    assert "Per-frame grain" in still and "Moving grain" not in still and "at least three frames" in still
    assert "frozen" not in still
    p, _ = AnalyzeFilm.execute(images)
    assert "cannot be compared" in CheckShot.execute(single, profile=p)[1]
    p, _ = AnalyzeFilm.execute(images, grain_mode="off")
    report = CheckShot.execute(images, profile=p)[1]
    assert "disabled in the profile" in report and "Less grain" not in report and "More grain" not in report


def test_frozen_grain_needs_measurable_texture_and_several_frames():
    grain = torch.randn(5, 96, 144, 3, generator=torch.Generator().manual_seed(65)) * (5 / 255)
    frozen = 0.5 + grain[:1].expand_as(grain)
    assert "Possible frozen grain" in CheckShot.execute(frozen)[1]
    for clip in [frozen[:2], 0.5 + grain, torch.full_like(grain, 0.5)]:
        assert "frozen" not in CheckShot.execute(clip)[1]


def test_peak_clipping_includes_frame_numbers_but_ignores_small_glints():
    images = chart()
    images[1, :, :24] = 0
    images[3, :32, :] = 1
    _, report, warned = CheckShot.execute(images)
    assert warned and "crushed blacks in shot frame 1" in report
    assert "clipped highlights in shot frame 3 (20.0%)" in report
    assert "Possible cut" not in report
    images = chart()
    images[1, 0, 0] = 1
    assert "clipped highlights" not in CheckShot.execute(images)[1]


@pytest.mark.parametrize("in_reference", [False, True])
@pytest.mark.parametrize("gain", [1., 0.35])
def test_cut_between_sampled_frames_prevents_pooled_measurements(in_reference, gain, monkeypatch):
    clip = torch.full((37, 48, 64, 3), 0.25 * gain)
    clip[14:] = 0.5 * gain
    clip[:, :4] = 0.95  # A small bright light stays in the shot.
    monkeypatch.setattr(check.optics, "_measure", lambda *args: pytest.fail("pooled a cut"))
    images, ref = (chart(), clip) if in_reference else (clip, None)
    out, report, warned = CheckShot.execute(images, reference=ref)
    label = "reference" if in_reference else "shot"
    assert warned and f"cut in {label} at frame 14" in report
    assert out is images and "Skipped shot-wide" in report and "No obvious cuts" not in report


@pytest.mark.parametrize("gain", [1., 0.25])
def test_color_cut_changes_hue_at_constant_luminance(gain):
    clip = torch.full((6, 64, 80, 3), 0.5)
    clip[3:, ..., 0] += 0.35
    clip[3:, ..., 1] -= 0.35 * 0.2126 / 0.7152
    assert "cut in shot at frame 3" in CheckShot.execute(clip * gain)[1]


@pytest.mark.parametrize("gain", [1., 0.35])
def test_flash_and_gradual_fade_do_not_split_the_shot(gain):
    clip = torch.linspace(0.25, 0.75, 12).view(-1, 1, 1, 1).expand(-1, 64, 64, 3).clone()
    clip[4] = 0.95
    assert "Possible cut" not in CheckShot.execute(clip * gain)[1]


def test_cut_sensitivity_follows_local_brightness():
    # The same change is small in the bright scene and large in the dark one.
    levels = [0.7, 0.7, 0.78, 0.78, 0.06, 0.06, 0.14, 0.14]
    clip = torch.tensor(levels).view(-1, 1, 1, 1).expand(-1, 48, 64, 3)
    report = CheckShot.execute(clip)[1]
    assert "Possible cut in shot at frames 4, 6." in report


def test_dark_pan_does_not_split_the_shot():
    rng = torch.Generator().manual_seed(119)
    film = 0.02 + 0.25 * torch.rand((64, 160, 3), generator=rng)
    pan = torch.stack([film[:, i:i + 96] for i in range(0, 65, 8)])
    assert "Possible cut" not in CheckShot.execute(pan)[1]


@pytest.mark.parametrize("in_reference", [False, True])
def test_near_black_noise_limits_cut_check_without_skipping_measurements(in_reference):
    rng = torch.Generator().manual_seed(77)
    dark = 0.02 + 0.01 * torch.rand((8, 64, 96, 3), generator=rng)
    dark[4:] += 4 / 255
    images, ref = (chart(), dark) if in_reference else (dark, None)
    _, report, _ = CheckShot.execute(images, reference=ref)
    label = "reference" if in_reference else "shot"
    assert f"Very dark frames in the {label} can hide cuts" in report
    assert "Possible cut" not in report and "No obvious cuts" not in report
    assert "Skipped shot-wide" not in report


def test_motion_blur_requires_directional_loss_of_detail_in_moving_regions():
    rng = np.random.default_rng(13)
    x = rng.random((128, 192), dtype=np.float32)
    frame = cv2.GaussianBlur(x, (0, 0), 0.7)

    def pan(a, step):
        frames = np.stack([np.roll(a, step * i, axis=1) for i in range(5)])
        return torch.from_numpy(frames)[..., None].expand(-1, -1, -1, 3)

    horizontal = cv2.blur(frame, (6, 1))
    assert "Possible existing motion blur" in CheckShot.execute(pan(horizontal, 10))[1]
    for clip in [pan(frame, 10), pan(horizontal, 0), pan(cv2.GaussianBlur(frame, (0, 0), 1.2), 10)]:
        assert "existing motion blur" not in CheckShot.execute(clip)[1]


def test_unmeasurable_detail_and_disjoint_tones():
    tiny = torch.full((3, 8, 15, 3), 0.5)
    out, report, warned = CheckShot.execute(tiny)
    assert warned and "Too few consistent edges" in report and "Too few grain samples" in report
    assert out is tiny
    low = torch.full((2, 48, 64, 3), 0.2)
    report = CheckShot.execute(low, reference=1 - low)[1]
    assert "No shared tones" in report and "Less grain" not in report


def test_input_validation():
    x = chart()
    with pytest.raises(ValueError, match="reference or profile"):
        CheckShot.execute(x, reference=x, profile={})
    with pytest.raises(ValueError, match="film profile"):
        CheckShot.execute(x, profile={})
    with pytest.raises(ValueError, match="Check Shot reference"):
        CheckShot.execute(x, reference=x[:0])
    with pytest.raises(ValueError, match="RGB"):
        CheckShot.execute(x[..., :1])
    x[2, 10, 10, 0] = float("nan")
    with pytest.raises(ValueError, match="shot frame 2"):
        CheckShot.execute(x)
