"""Film Grain's synthesis: the spectrum and strength it promises, independence from how a shot is chunked, no lifted
blacks, colorless grain at color 0, and grain that keeps its look across resolutions."""
import math

import numpy as np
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


@pytest.mark.parametrize("name", [s for s in fg.STOCKS if "black-and-white" in s])
def test_black_and_white_grain_is_colorless_at_any_color(name):
    n = grain(64, 64, stock=fg.STOCKS[name], color=2.0).noise(range(2), 0)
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


def test_existing_stock_choices_keep_their_order_and_default():
    assert fg.FilmGrain.STOCKS[:6] == [
        "16 mm color, 1950s (measured)", "color negative, fine grain", "color negative, fast",
        "color reversal", "black-and-white, fine grain", "black-and-white, fast",
    ]


@pytest.mark.parametrize("stock,gauge", [
    ("65 mm color, fine grain", "65 mm"),
    ("35 mm color, pushed", "35 mm"),
    ("Super 16 color, documentary", "Super 16"),
    ("16 mm black-and-white, newsreel", "16 mm"),
    ("Super 8 color, home movie", "Super 8"),
    ("8 mm black-and-white, reversal", "8 mm"),
])
def test_preset_uses_its_own_gauge_unless_overridden(cpu_node, stock, gauge):
    assert stock in cpu_node.STOCKS
    frames = torch.full((2, 48, 64, 3), 0.4)

    def run(choice):
        return cpu_node.execute(frames, stock, choice, 1., 1., 1., 1., 1., 17)

    result, report = run(fg.FROM_STOCK)
    assert stock in report and f"Gauge {gauge}," in report
    assert torch.equal(result, run(gauge)[0])
    assert not torch.equal(result[0], result[1])
    other = "35 mm" if gauge != "35 mm" else "Super 8"
    changed, report = run(other)
    assert f"Gauge {other} (overrides {gauge})" in report and not torch.equal(result, changed)


def test_presets_change_texture_and_tonal_response_at_the_same_gauge():
    tones = torch.tensor([0.2, 0.7]).view(2, 1, 1, 1).expand(2, 3, 64, 64)

    def amounts(name):
        g, _ = fg.stock_grain(name, 64, 64, "cpu", gauge="16 mm")
        return g.amount(tones, 1., 1., 1.).mean(dim=(1, 2, 3))

    dark, light = amounts("35 mm color, pushed")
    assert dark > light
    dark, light = amounts("16 mm black-and-white, newsreel")
    assert light > dark
    assert torch.all(amounts("65 mm color, fine grain") < amounts("Super 8 color, home movie"))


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
    fine = fg._band_shares(g.p, g.nu0, STOCK["q"])
    coarse = fg._band_shares(g.p, g.nu0 / 3, STOCK["q"])
    assert sum(fine) == pytest.approx(1.0)
    assert coarse[0] < fine[0] and coarse[3] > fine[3]


def test_no_grain_free_halo_around_a_thin_white_line():
    """The black/white cap is per pixel: gray right next to a white line keeps its grain."""
    x = torch.full((4, 256, 256, 3), 0.45)
    x[:, :, 127:129] = 1.0
    y = fg.add_grain(x, grain(256, 256), 0, 1.0, 1.0, 1.0) - x
    far = float(y[:, :, 20:100].std())
    near = float(y[:, :, 131:134].std())
    assert near > 0.8 * far
    assert torch.equal(y[:, :, 127:129], torch.zeros_like(y[:, :, 127:129]))


def test_filter_is_float32_on_the_device():
    f = fg._filter(32, 48, fg.P_REF, 14.5, 1.6, torch.device("cpu"))
    assert f.dtype == torch.float32 and f.shape == (32, 25)


def edge_correlation(g):
    """Correlation between a frame's first and last column, per field: the noise is circular over the padded width,
    so it is the filter's autocorrelation at a lag of w - 1."""
    ac = torch.fft.irfft2(g.filt.double() ** 2, s=(g.hp, g.wp))
    return (ac[:, 0, g.w - 1] / ac[:, 0, 0]).abs().max()


def test_coarse_grain_does_not_wrap_between_opposite_edges():
    """Very coarse grain (8 mm at size 4, 4K wide) gets enough padding that the left and right edges stay independent;
    the fixed 32 px pad left them visibly correlated."""
    g = grain(8, 3840, gauge="8 mm", size=4.0)
    assert g.pad > fg.PAD
    assert edge_correlation(g) < 0.05
    g.hp, g.wp = fg._fast_len(8 + fg.PAD), fg._fast_len(3840 + fg.PAD)
    luma = fg._filter(g.hp, g.wp, g.p, g.nu0, STOCK["q"], "cpu")
    chroma = fg._filter(g.hp, g.wp, g.p, g.nu0 / STOCK["chroma_scale"], STOCK["q"], "cpu")
    g.filt = torch.stack([luma, chroma])
    assert edge_correlation(g) > 0.1


@pytest.mark.parametrize("h, w", [(1, 1), (5, 7), (12, 12)])
def test_tiny_frames_work(h, w):
    y = fg.add_grain(torch.rand(2, h, w, 3), grain(h, w), 0, 1.0, 1.0, 1.0)
    assert y.shape == (2, h, w, 3)


def still_clip(n=3, size=128, v=0.45):
    """The same frame n times: gray with gentle large-scale shading, so there are flat pixels to measure."""
    gen = torch.Generator().manual_seed(0)
    blobs = F.interpolate(torch.rand(1, 3, 4, 4, generator=gen), size=(size, size), mode="bicubic", align_corners=False)
    frame = v + 0.05 * blobs[0].movedim(0, -1)
    return frame[None].expand(n, -1, -1, -1).contiguous()


def test_a_held_still_measures_zero_moving_grain():
    x = still_clip()
    y = fg.add_grain(x, grain(128, 128), 0, 1.0, 1.0, 1.0)
    mg = fg._moving_grain(x, y, torch.device("cpu"))
    assert mg[0, 1] == 0 and mg[1, 1] > 0.5


def test_moving_grain_is_measured_inside_the_mask_only():
    x = still_clip()
    y = fg.add_grain(x, grain(128, 128), 0, 1.0, 1.0, 1.0)
    mg = fg._moving_grain(x, y, torch.device("cpu"), mask=torch.zeros(3, 128, 128))
    assert np.isnan(mg).all()


def report(mg, strength=1.0):
    g = grain(128, 128)
    return fg._report("16 mm color, 1950s (measured)", "16 mm", g, strength, mg)


def test_report_warns_only_on_input_that_is_already_grainy():
    quiet = np.array([[0.3, 0.45, 0.3], [1.0, 1.3, 1.0]])
    grainy = np.array([[0.9, 1.2, 0.8], [1.3, 1.7, 1.2]])
    assert not any("WARNING" in s for s in report(quiet))
    assert not any("WARNING" in s for s in report(quiet, strength=0.0))
    assert report(grainy)[0].startswith("WARNING")
    assert not any("%" in s and "WARNING" in s for s in report(grainy))


def test_report_without_moving_grain_says_why():
    assert any("not measured" in s for s in report(None))


@pytest.fixture
def cpu_node(monkeypatch):
    monkeypatch.setattr(fg.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(fg.io, "NodeOutput", lambda *a, **k: a)
    return fg.FilmGrain


def test_execute_at_strength_zero_with_a_mask_changes_nothing_and_does_not_warn(cpu_node):
    x = still_clip()
    out, text = cpu_node.execute(x, cpu_node.STOCKS[0], "from stock", 0.0, 1.0, 1.0, 1.0, 1.0, 0,
                                 mask=torch.ones(1, 64, 64))
    assert torch.equal(out, x)
    assert "WARNING" not in text and "nan" not in text and "inf" not in text


def test_execute_on_tiny_frames(cpu_node):
    out, text = cpu_node.execute(torch.rand(3, 5, 7, 3), cpu_node.STOCKS[0], "35 mm", 1.0, 1.0, 1.0, 1.0, 1.0, 0)
    assert out.shape == (3, 5, 7, 3) and "not measured" in text


def test_a_low_mask_is_still_measured():
    """A mask that only turns the grain down (0.4 everywhere) still gets its grain measured."""
    x = still_clip()
    y = fg.add_grain(x, grain(128, 128), 0, 1.0, 1.0, 1.0, mask=torch.full((3, 128, 128), 0.4))
    mg = fg._moving_grain(x, y, torch.device("cpu"), mask=torch.full((3, 128, 128), 0.4))
    assert not np.isnan(mg[0, 1]) and mg[1, 1] > 0


def test_a_mask_that_switches_on_is_measured_only_where_it_was_on_in_both_frames():
    x = still_clip(4)
    m = torch.tensor([0.0, 1.0, 0.0, 1.0])[:, None, None].expand(4, 128, 128)
    y = fg.add_grain(x, grain(128, 128), 0, 1.0, 1.0, 1.0, mask=m)
    assert np.isnan(fg._moving_grain(x, y, torch.device("cpu"), mask=m)).all()


def test_a_pair_across_a_cut_is_left_out():
    """Two held stills cut together measure like one held still; unrelated frames measure nothing."""
    a, b = still_clip(4, v=0.3), still_clip(4, v=0.7)
    cut = torch.cat([a, b])
    mg = fg._moving_grain(cut, cut, torch.device("cpu"))
    assert np.nanmax(mg[0]) == 0
    unrelated = torch.stack([still_clip(1, v=v)[0] for v in (0.25, 0.75, 0.3, 0.8, 0.2, 0.7)])
    assert np.isnan(fg._moving_grain(unrelated, unrelated, torch.device("cpu"))).all()


def test_execute_on_a_gray_batch_and_a_2d_mask(cpu_node):
    x = torch.rand(3, 40, 48, 1)
    out, _ = cpu_node.execute(x, cpu_node.STOCKS[0], "8 mm", 1.0, 1.0, 1.0, 1.0, 1.0, 0, mask=torch.ones(20, 24))
    assert out.shape == (3, 40, 48, 3)
    assert not torch.equal(out, x.expand(-1, -1, -1, 3))


def test_a_single_small_mask_is_resized_then_repeated(cpu_node):
    x = still_clip(3, size=64)
    small = torch.zeros(1, 32, 32)
    small[:, :, 16:] = 1
    out, _ = cpu_node.execute(x, cpu_node.STOCKS[0], "16 mm", 1.0, 1.0, 1.0, 1.0, 1.0, 0, mask=small)
    assert torch.equal(out[:, :, :28], x[:, :, :28])
    assert not torch.equal(out[:, :, 36:], x[:, :, 36:])


def test_chunk_follows_the_padded_size():
    assert fg._chunk(1080 + 32, 1920 + 32) > fg._chunk(1080 + 471, 1920 + 471) >= 1
    assert fg._chunk(8, 8) == 16
