"""Film Grain's synthesis: the spectrum and strength it promises, independence from how a shot is chunked, no lifted
blacks, colorless grain at color 0, and grain that keeps its look across resolutions."""
import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given
from hypothesis import strategies as st

from filmcomp import film_grain as fg

STOCK = fg.STOCKS["16 mm color, 1950s (measured)"]


def grain(h=96, w=128, stock=STOCK, gauge="16 mm", size=1.0, color=1.0):
    return fg._Grain(stock, h, w, fg.GAUGES[gauge], size, color, torch.device("cpu"))


@given(st.integers(1, 5000))
def test_fast_len_is_smallest_5_smooth(n):
    m = fg._fast_len(n)
    assert m >= n
    for k in range(n, m):
        r = k
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        assert r != 1
    for p in (2, 3, 5):
        while m % p == 0:
            m //= p
    assert m == 1


def test_noise_has_unit_std_times_the_channel_gains():
    g = grain(256, 256)
    assert torch.allclose(g.gains, torch.tensor(STOCK["gains"]))
    n = g.noise(range(8), seed=1)
    std = n.std(dim=(0, 2, 3))
    assert torch.allclose(std, g.gains, rtol=0.03)
    assert n.mean().abs() < 0.01


def test_spectrum_follows_the_stock():
    g = grain(256, 256, color=0.0)
    n = g.noise(range(24), seed=2)[:, 0]
    p = (torch.fft.fft2(n).abs() ** 2).mean(0)
    f = fg._freq(256, 256)
    want = fg._shape(f, g.p, g.nu0, STOCK["q"])
    for lo, hi in ((0.02, 0.06), (0.06, 0.12), (0.12, 0.25), (0.25, 0.5)):
        m = (f >= lo) & (f < hi)
        got_ratio = float(p[m].mean() / p[(f >= 0.02) & (f < 0.06)].mean())
        want_ratio = float(want[m].mean() / want[(f >= 0.02) & (f < 0.06)].mean())
        assert got_ratio == pytest.approx(want_ratio, rel=0.15)


def test_frames_do_not_depend_on_chunking():
    x = torch.rand(7, 40, 56, 3)
    g = grain(40, 56)
    a = fg.add_grain(x, g, 5, 1.0, 1.0, 1.0, chunk=1)
    b = fg.add_grain(x, g, 5, 1.0, 1.0, 1.0, chunk=3)
    # batched FFTs round differently in the last bit; the chunk size only depends on the frame size, so the same
    # settings still give identical output
    assert torch.allclose(a, b, rtol=0, atol=1e-6)
    c = fg.add_grain(x, g, 6, 1.0, 1.0, 1.0, chunk=3)
    assert not torch.equal(a, c)


def test_every_frame_gets_new_grain():
    x = torch.full((4, 64, 64, 3), 0.45)
    y = fg.add_grain(x, grain(64, 64), 0, 1.0, 1.0, 1.0) - x
    c = torch.corrcoef(y[..., 1].reshape(4, -1))
    assert c[~torch.eye(4, dtype=torch.bool)].abs().max() < 0.1


@pytest.mark.parametrize("v", [0.0, 0.01, 0.5, 0.99, 1.0])
def test_no_lifted_blacks_or_dulled_whites(v):
    x = torch.full((4, 128, 128, 3), v)
    y = fg.add_grain(x, grain(128, 128), 0, 4.0, 2.0, 2.0)
    assert abs(float((y - x).mean())) < 0.1 / 255
    if v in (0.0, 1.0):
        assert torch.equal(y, x)


def test_black_next_to_white_stays_black():
    x = torch.zeros(2, 128, 128, 3)
    x[:, :, 64:] = 0.9
    y = fg.add_grain(x, grain(128, 128), 0, 4.0, 2.0, 2.0)
    assert torch.equal(y[:, :, :64], x[:, :, :64])


def test_color_zero_is_colorless():
    n = grain(64, 64, color=0.0).noise(range(2), 0)
    assert torch.equal(n[:, 0], n[:, 1]) and torch.equal(n[:, 0], n[:, 2])


def test_channels_share_the_stocks_correlation():
    n = grain(256, 256).noise(range(6), 0)
    c = torch.corrcoef(n.movedim(1, 0).reshape(3, -1))
    assert float(c[0, 1]) == pytest.approx(STOCK["rho"], abs=0.05)


def test_black_and_white_grain_is_colorless_at_any_color():
    n = grain(64, 64, stock=fg.STOCKS["black-and-white, fast"], color=2.0).noise(range(2), 0)
    assert torch.allclose(n[:, 0], n[:, 1]) and torch.allclose(n[:, 0], n[:, 2])


def test_strength_follows_the_tone_curve():
    v0, wd, fl = STOCK["tone"]
    g = grain(128, 128)
    for v in (0.1, v0, 0.8):
        x = torch.full((1, 3, 128, 128), v)
        a = float(g.amount(x, 1.0, 1.0, 1.0)[0, 1].mean())
        assert a == pytest.approx(g.std * (fl + (1 - fl) * math.exp(-(v - v0) ** 2 / (2 * wd * wd))), rel=0.02)


def test_shadows_and_highlights_scale_only_their_end():
    g = grain(128, 128)
    v0 = STOCK["tone"][0]
    a = lambda v, s, h: float(g.amount(torch.full((1, 3, 128, 128), v), 1.0, s, h)[0, 1].mean())
    assert a(v0, 0.0, 0.0) == pytest.approx(a(v0, 1.0, 1.0))
    assert a(0.1, 0.5, 1.0) < a(0.1, 1.0, 1.0)
    assert a(0.1, 1.0, 0.0) == pytest.approx(a(0.1, 1.0, 1.0))
    assert a(0.85, 1.0, 1.5) > a(0.85, 1.0, 1.0)


def test_size_keeps_strength_at_the_reference_sampling():
    for size in (0.5, 1.0, 3.0):
        assert fg._pixel_std(STOCK, fg.P_REF, size) == pytest.approx(STOCK["sigma"])


def test_smaller_gauge_is_grainier():
    stds = [grain(256, 256, gauge=k).std for k in ("8 mm", "16 mm", "35 mm", "65 mm")]
    assert stds == sorted(stds, reverse=True)


def test_grain_looks_the_same_at_twice_the_resolution():
    """A frame made at 2x and shrunk back has grain of about the strength made directly at 1x."""
    lo = grain(192, 256).noise(range(6), 0)
    hi = grain(384, 512).noise(range(6), 0) * (grain(384, 512).std / grain(192, 256).std)
    shrunk = F.avg_pool2d(hi, 2)
    assert float(shrunk.std()) == pytest.approx(float(lo.std()), rel=0.15)


def test_mask_zero_leaves_the_picture_alone():
    x = torch.rand(3, 48, 64, 3)
    m = torch.zeros(3, 48, 64)
    m[:, :, 32:] = 1
    y = fg.add_grain(x, grain(48, 64), 0, 1.0, 1.0, 1.0, mask=m)
    assert torch.equal(y[:, :, :32], x[:, :, :32])
    assert not torch.equal(y[:, :, 32:], x[:, :, 32:])


def test_band_shares_sum_to_one_and_follow_size():
    g = grain(256, 256)
    fine = fg._band_shares(g.hp, g.wp, g.p, g.nu0, STOCK["q"])
    coarse = fg._band_shares(g.hp, g.wp, g.p, g.nu0 / 3, STOCK["q"])
    assert sum(fine) == pytest.approx(1.0)
    assert coarse[0] < fine[0] and coarse[3] > fine[3]
