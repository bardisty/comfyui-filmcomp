"""Known edge displacements, isolated highlight spread and exact passthroughs."""

import cv2
import numpy as np
import pytest
import torch

from filmcomp import optics


def chart():
    x = np.full((480, 640, 3), 0.12, np.float32)
    for j in range(28, 467, 52):
        for i in range(21, 620, 52):
            x[j : j + 25, i : i + 26] = [0.98] * 3 if (j // 52 + i // 52) % 2 else [0.9, 0.55, 0.3]
    return x


def measure(x):
    return optics._measure(torch.from_numpy(x[None]), 640)


def test_radial_vs_constant_shift():
    x = chart()
    # Independent inverse mapping for a known displacement at the corners.
    y, u = np.indices(x.shape[:2], dtype=np.float32)
    for c, shift in [(0, 0.9), (2, -0.6)]:
        x[..., c] = cv2.remap(
            x[..., c], u - (u - 319.5) * shift / 399.3, y - (y - 239.5) * shift / 399.3, cv2.INTER_LINEAR
        )
    assert measure(x)[:2] == pytest.approx((0.9, -0.6), abs=0.05)
    x = chart()
    x[..., 0] = np.roll(x[..., 0], 1, axis=1)
    assert measure(x)[0] == 0.0


def test_corrects_only_missing_chroma_variance():
    x = chart()
    blurred = optics._apply(x, optics._Optics(chroma=2.0))
    np.testing.assert_allclose(blurred @ optics._LUMA, x @ optics._LUMA, atol=2e-6)
    source = measure(optics._apply(x, optics._Optics(chroma=1.0)))
    target = measure(blurred)
    assert optics._match(source, target, 1).chroma == pytest.approx(3**0.5, abs=0.1)
    assert optics._match(target, source, 1).chroma == 0.0


@pytest.mark.parametrize("effect", ["bloom", "halation"])
def test_highlight_spread(effect):
    x = chart()
    s = optics._Optics(**{effect: 0.12})
    out = optics._apply(x, s)
    b, h = measure(out)[3:5]
    if effect == "bloom":
        assert 0.05 < b < 0.16 and h < 0.005
    else:
        assert 0.05 < h < 0.16 and b < 0.005
    gray = np.full_like(x, 0.25)
    np.testing.assert_array_equal(optics._apply(gray, s), gray)
    # Opposite edge of the frame must not receive wrapped light.
    gray[:, :8] = 1
    np.testing.assert_allclose(optics._apply(gray, s)[:, -20:], 0.25, atol=1e-6)


def test_auto_skips_without_evidence():
    blank = torch.zeros((3, 128, 128, 3))
    s, lines, detected = optics._resolve(blank, blank, True, 1, 1, 1, 1, 1)
    assert detected is None
    assert s == optics._Optics()
    assert sum("skipped" in line for line in lines) == 6
    with pytest.raises(ValueError, match="connect film"):
        optics._resolve(blank, None, True, 0, 0, 0, 0, 0)


def test_matching_twice_does_not_stack_known_effects():
    x = chart()
    s = measure(optics._apply(x, optics._Optics(red=0.7, blue=-0.6, chroma=1.2, bloom=0.08)))
    assert optics._match(s, s, 1) == optics._Optics()
    assert optics._match(s, measure(x), 1) == optics._Optics()


@pytest.fixture
def execute(monkeypatch):
    monkeypatch.setattr(optics.io, "NodeOutput", lambda x, text, **kwargs: x)
    return optics.MatchFilmOptics.execute


def test_mask_and_frame_consistency(execute):
    x = torch.from_numpy(chart()).repeat(3, 1, 1, 1)
    x = torch.cat([x, torch.rand_like(x[..., :1])], dim=-1)
    mask = torch.zeros(1, 240, 320)
    mask[:, :, :160] = 1
    result = execute(x, 1, False, 1, -1, 2, 0.1, 0.1, mask=mask)
    assert torch.equal(result[0, ..., :3], result[2, ..., :3])
    assert torch.equal(result[..., 3], x[..., 3])
    assert torch.equal(result[:, :, 330:], x[:, :, 330:])
    assert not torch.equal(result[:, :, :300], x[:, :, :300])
    assert result.min() >= 0 and result.max() <= 1
    with pytest.raises(ValueError, match="mask"):
        execute(x, 1, False, 1, -1, 2, 0.1, 0.1, mask=mask.repeat(2, 1, 1))


def test_exact_bypass(execute):
    x = torch.rand(2, 12, 8, 3)
    assert execute(x, 0, True, 0, 0, 0, 0, 0) is x
    assert execute(x, 1, False, 0, 0, 0, 0, 0) is x
    assert execute(x, 1, True, 0, 0, 0, 0, 0, film=x) is x


def test_detect_then_replay(monkeypatch):
    monkeypatch.setattr(optics.io, "NodeOutput", lambda x, text, ui: (x, ui))
    execute = optics.MatchFilmOptics.execute
    x = torch.from_numpy(chart()[None])
    film = torch.from_numpy(optics._apply(chart(), optics._Optics(red=0.65, blue=-0.45, bloom=0.08))[None])
    first, ui = execute(x, 0.72, True, 0, 0, 0, 0, 0, film=film)
    (controls,) = ui["filmcomp_detected"]
    assert controls["auto_detect"] is False
    assert controls["red_shift"] > 0 and controls["blue_shift"] < 0
    assert not torch.equal(first, x)
    assert "strength" not in controls
    replay, ui = execute(x, 0.72, **controls)
    assert torch.equal(first, replay)
    assert "filmcomp_detected" not in ui
    assert np.isnan(optics.MatchFilmOptics.fingerprint_inputs(auto_detect=True))
    assert optics.MatchFilmOptics.fingerprint_inputs(auto_detect=False) is None


def test_writeback_requires_evidence(monkeypatch):
    monkeypatch.setattr(optics.io, "NodeOutput", lambda x, text, ui: ui)
    execute = optics.MatchFilmOptics.execute
    x = torch.from_numpy(chart()[None])
    assert "filmcomp_detected" not in execute(x, 0, True, 1, 1, 1, 1, 1)
    assert "filmcomp_detected" not in execute(x, 1, True, 1, 1, 1, 1, 1, film=torch.zeros_like(x))
    ui = execute(x, 1, True, 1, 1, 1, 1, 1, film=x)
    assert ui["filmcomp_detected"][0] == dict(
        auto_detect=False, red_shift=0, blue_shift=0, chroma_softness=0, bloom=0, halation=0, optical_softness=0
    )


def test_partial_detection_and_large_output(monkeypatch):
    samples = iter([(0, 0, 0, None, None, 0), (1.5, -1.5, 9, 0.1, None, 4)])
    monkeypatch.setattr(optics, "_measure", lambda *args: next(samples))
    x = torch.empty(1, 32, 640, 3)
    settings, lines, controls = optics._resolve(x, x[:, :, :64], True, 0, 0, 0, 1, 1)
    assert settings == optics._Optics(8, -8, 10, 0, 0, 10)
    assert controls == dict(
        auto_detect=False, red_shift=8, blue_shift=-8, chroma_softness=10, bloom=0, halation=0, optical_softness=10
    )
    assert sum("skipped" in line for line in lines) == 2


@pytest.mark.parametrize("width", [5, 24])
def test_edge_softness_on_neon_lines_and_steps(width):
    x = np.full((240, 320, 3), 0.05, np.float32)
    for i in range(20, 290, 40):
        x[:, i : i + width] = 0.95
    film = cv2.GaussianBlur(x, (0, 0), 1.0)
    src, ref = measure(x), measure(film)
    correction = optics._match(src, ref, 1)
    assert correction.softness == pytest.approx(1, abs=0.15)
    result = measure(optics._apply(x, correction))
    assert abs(result[5] - ref[5]) < 0.2
    assert optics._match(ref, src, 1).softness == 0
    assert optics._match(ref, ref, 1).softness == 0


def test_temporal_disagreement_skips_shift():
    x = chart()
    frames = [optics._apply(x, optics._Optics(red=r, blue=-0.65)) for r in [-1, 1] * 4]
    red, blue = optics._measure(torch.from_numpy(np.stack(frames)), 640)[:2]
    assert red is None
    assert blue == pytest.approx(-0.65, abs=0.06)


def test_subpixel_blur_variance():
    kernel = cv2.getGaussianKernel(9, optics._kernel_sigma(0.16)).ravel()
    assert kernel @ np.arange(-4, 5) ** 2 == pytest.approx(0.16, abs=0.002)


def test_measure_mask_selects_edges_without_limiting_output(execute):
    x = chart()
    film = x.copy()
    film[:, :320] = cv2.GaussianBlur(x[:, :320], (0, 0), 1.3)
    a, b = [torch.from_numpy(z[None]) for z in (x, film)]
    left = torch.zeros(1, 240, 320)
    left[:, :, :145] = 1
    result = execute(a, 1, True, 0, 0, 0, 0, 0, film=b, measure_mask=left)
    assert not torch.equal(result[:, :, 400:], a[:, :, 400:])
    limited = execute(a, 1, True, 0, 0, 0, 0, 0, film=b, measure_mask=left, mask=left)
    assert torch.equal(limited[:, :, 400:], a[:, :, 400:])
    assert torch.equal(limited[:, :, :250], result[:, :, :250])
    right = left.flip(2)
    assert execute(a, 1, True, 0, 0, 0, 0, 0, film=b, measure_mask=right) is a


def test_measure_mask_empty_static_and_tracked():
    x = torch.from_numpy(chart()[None]).repeat(3, 1, 1, 1)
    mask = torch.ones(1, 48, 64)
    assert optics._measure(x, 640, mask) == optics._measure(x, 640)
    assert optics._measure(x, 640, mask * 0.5) == (None,) * 6
    tracked = mask.repeat(3, 1, 1)
    tracked[1:] = 0
    assert optics._measure(x, 640, tracked)[5] is None
    with pytest.raises(ValueError, match="measure_mask"):
        optics._measure(x, 640, tracked[:2])


@pytest.mark.parametrize("width, height", [(1920, 1080), (3840, 2160)])
def test_native_edge_sampling(width, height):
    # Use the node's automatic resolution selection. A 960 px proxy loses this blur at 4K.
    x = cv2.resize(chart(), (width, height), interpolation=cv2.INTER_NEAREST)
    ref = cv2.GaussianBlur(x, (0, 0), 1.5)
    result, _, _ = optics._resolve(torch.from_numpy(x[None]), torch.from_numpy(ref[None]), True, 0, 0, 0, 0, 0)
    assert result.softness == pytest.approx(1.5, abs=0.12)
    assert result.red == result.blue == 0


def test_tile_offsets_preserve_optical_center():
    x = cv2.resize(chart(), (1920, 1080), interpolation=cv2.INTER_NEAREST)
    ref = optics._apply(x, optics._Optics(red=0.85, blue=-0.55))
    region = torch.ones(1, 108, 192)
    region[:, :, 70:122] = 0
    measured = optics._measure(torch.from_numpy(ref[None]), 1920, region)
    assert measured[:2] == pytest.approx((0.85, -0.55), abs=0.05)


def test_one_masked_frame_cannot_set_any_shot_controls():
    x = torch.from_numpy(chart()[None]).expand(8, -1, -1, -1)
    mask = torch.zeros(8, 480, 640)
    mask[0] = 1
    assert all(v is not None for v in measure(chart()))
    assert optics._measure(x, 640, mask) == (None,) * 6
    assert optics._resolve(x, x, True, 0, 0, 0, 0, 0, measure_mask=mask)[2] is None


@pytest.mark.parametrize("effect,index", [("chroma", 2), ("bloom", 3), ("halation", 4)])
def test_inconsistent_frames_do_not_set_effect(effect, index):
    x = chart()
    y = optics._apply(x, optics._Optics(**{effect: 2 if effect == "chroma" else 0.12}))
    assert optics._measure(torch.from_numpy(np.stack([x, y] * 4)), 640)[index] is None
    assert optics._measure(torch.from_numpy(np.stack([y] * 6 + [x] * 2)), 640)[index] == pytest.approx(
        measure(y)[index]
    )


def test_clean_moving_digital_edges_need_no_correction(execute):
    # Different framing and motion, identical clean optics.
    x = chart()
    a = torch.from_numpy(np.stack([np.roll(x, i, axis=1) for i in range(8)]))
    b = torch.from_numpy(np.stack([np.roll(x, 2 * i, axis=0) for i in range(8)]))
    assert execute(a, 1, True, 0, 0, 0, 0, 0, film=b) is a
