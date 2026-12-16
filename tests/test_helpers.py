"""Properties of the smaller numeric helpers: frame rates, camera canvas margins, the tone LUT, NNLS, mask frames and
dilation."""
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from filmcomp.camera import _margins, _shifted
from filmcomp.grain import _nnls
from filmcomp.look import _tone_lut
from filmcomp.ops import _dilate, _frames, _max_square
from filmcomp import write
from filmcomp.write import frame_rate, sidecar


@pytest.mark.parametrize("fps, rate", [(23.976, "24000/1001"), (24000 / 1001, "24000/1001"), (24.0, "24/1"),
                                       (25.0, "25/1"), (29.97, "30000/1001"), (59.94, "60000/1001"), (30.0, "30/1")])
def test_frame_rate_known_rates(fps, rate):
    assert frame_rate(fps) == rate


@given(st.floats(1, 240))
def test_frame_rate_is_a_close_fraction(fps):
    num, den = map(int, frame_rate(fps).split("/"))
    assert num > 0 and 0 < den <= 1001
    assert abs(Fraction(num, den) - Fraction(fps)) <= Fraction(1, 1000)



@pytest.mark.parametrize("disabled", [False, True])
def test_sidecar_honors_disable_metadata(monkeypatch, disabled):
    monkeypatch.setattr(write.args, "disable_metadata", disabled, raising=False)
    prompt = {"1": {"class_type": "FilmCompWriteVideo", "inputs": {"filename_prefix": "video/shot"}}}
    side = sidecar("/out/video/shot_00001_.mov", "/out/video/shot_00001_review.mp4", 48, 1920, 1080, "24000/1001",
                   "fmt", prompt)
    assert side["file"] == "shot_00001_.mov" and side["review"] == "shot_00001_review.mp4"
    assert ("prompt" not in side) if disabled else (side["prompt"] is prompt)

@st.composite
def tracks(draw):
    """A camera track of homographies near the identity: translation, small rotation, zoom and a little perspective."""
    W, H = draw(st.integers(64, 2048)), draw(st.integers(64, 2048))
    mats = []
    for _ in range(draw(st.integers(1, 8))):
        a = draw(st.floats(-0.1, 0.1))
        s = draw(st.floats(0.8, 1.25))
        tx, ty = draw(st.floats(-0.2, 0.2)) * W, draw(st.floats(-0.2, 0.2)) * H
        px, py = draw(st.floats(-1e-5, 1e-5)), draw(st.floats(-1e-5, 1e-5))
        mats.append([[s * np.cos(a), -s * np.sin(a), tx], [s * np.sin(a), s * np.cos(a), ty], [px, py, 1.0]])
    return {"width": W, "height": H, "matrices": mats}


@given(tracks())
def test_canvas_margins_hold_every_warped_frame(track):
    W, H = track["width"], track["height"]
    ox, oy, cw, ch = _margins(track)
    assert ox % 8 == 0 and oy % 8 == 0 and cw % 8 == 0 and ch % 8 == 0
    assert ox >= 0 and oy >= 0
    assert ox + W <= cw and oy + H <= ch  # the reference frame itself
    corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float64).T
    for t in range(len(track["matrices"])):
        p = _shifted(track, t, ox, oy) @ corners
        p = p[:2] / p[2]
        assert (p[0] >= -1e-6).all() and (p[0] <= cw + 1e-6).all()
        assert (p[1] >= -1e-6).all() and (p[1] <= ch + 1e-6).all()


lumas = arrays(np.float32, st.integers(8, 400), elements=st.floats(0, 1, width=32))


@given(lumas, lumas)
def test_tone_lut_rises_and_stays_in_range(film, rend):
    lut, _ = _tone_lut(torch.from_numpy(film), torch.from_numpy(rend), size=256)
    assert lut.shape == (256,)
    assert (lut.diff() >= -1e-6).all()
    assert float(lut.min()) >= 0 and float(lut.max()) <= 1


matrices = arrays(np.float64, (3, 3), elements=st.floats(-2, 2))
vectors = arrays(np.float64, 3, elements=st.floats(-2, 2))


@given(matrices, vectors)
def test_nnls_is_non_negative_and_no_worse_than_its_start(A, b):
    # a degenerate A (subnormal entries) has no finite start to compare with
    assume(_check_nnls(torch.from_numpy(A), torch.from_numpy(b)))


def test_nnls_is_no_worse_than_its_start_when_it_is_near_the_float_limit():
    """A subnormal entry gives a start of ~9e307: the rounding allowance overflowed to inf, times A's zeros NaN."""
    A = torch.zeros((3, 3), dtype=torch.float64)
    A[0, 0] = 2.0 ** -1023
    assert _check_nnls(A, torch.ones(3, dtype=torch.float64))


def _check_nnls(A, b):
    x = _nnls(A, b)
    assert torch.isfinite(x).all() and (x >= 0).all()
    x0 = torch.clamp(torch.linalg.lstsq(A, b[:, None]).solution[:, 0], min=0)
    if not torch.isfinite(x0).all():
        return False
    # a nearly singular A gives a huge least-squares start (|x0| ~ 1e14 at condition ~1e15), where float64 rounding
    # in A @ x alone is ~0.1: allow that much (the usual bound, eps * |A| |x|, taken without squaring so it can't
    # overflow), which stays ~1e-14 for the well-conditioned matrices the node uses. |x| is scaled to at most 1 first,
    # so a start near the float limit can't overflow
    k = max(float(x0.abs().max()), float(x.abs().max()), 1.0)
    rounding = 64 * torch.finfo(torch.float64).eps * float((A.abs() @ (x0.abs() / k + x.abs() / k)).sum()) * k
    assert torch.linalg.norm(A @ x - b) <= torch.linalg.norm(A @ x0 - b) + 1e-9 + rounding
    return True


def test_nnls_is_finite_for_a_degenerate_matrix():
    """Subnormal entries make the least-squares start infinite; the result must still be finite and >= 0."""
    A = torch.full((3, 3), 2.22507386e-313, dtype=torch.float64)
    x = _nnls(A, torch.ones(3, dtype=torch.float64))
    assert torch.isfinite(x).all() and (x >= 0).all()


def test_nnls_tolerates_a_nearly_singular_matrix():
    """The kind of case that failed the property test at random: rank one plus 1e-14."""
    g = torch.Generator().manual_seed(0)
    A = torch.rand(3, 1, generator=g, dtype=torch.float64) @ torch.rand(1, 3, generator=g, dtype=torch.float64)
    A = A + 1e-14 * torch.rand(3, 3, generator=g, dtype=torch.float64)
    b = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64)
    x = _nnls(A, b)
    assert (x >= 0).all() and torch.isfinite(x).all()


@pytest.mark.parametrize("A, b, best", [   # #64: solving A.T A missed the first; an early bare solve, the second
    ([[1.1920929e-07, 1.078125, 1.0], [0.0, 6.10351562e-05, 0.0], [1.5, 0.0, 0.0]], [1.0, 0.0, 0.0], 0.0),
    ([[-4.191617568643258, 1.1666286862365898, 1.1935776104126998], [4.7078758979933975, -0.2835687278512507,
      -1.7190143873426444], [-0.8573461549180895, 3.1870103089109856, -0.842562267170405]],
     [0.8551170044367318, -1.4667170453438256, 1.1239132221323596], 0.5242227552)])
def test_nnls_reaches_the_optimum_on_a_nearly_singular_matrix(A, b, best):
    A, b = torch.tensor(A, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    assert float(torch.linalg.norm(A @ _nnls(A, b) - b)) < best + 1e-9


@given(st.integers(1, 6), st.integers(1, 6))
def test_frames_repeats_one_frame_cuts_long_ones_and_names_short_ones(k, n):
    m = torch.arange(k, dtype=torch.float32).view(k, 1, 1).expand(k, 4, 4)
    if k == 1 or k >= n:
        out = _frames(m, n, "Node", "mask")
        assert out.shape[0] == n
        expected = torch.zeros(n) if k == 1 else torch.arange(n, dtype=torch.float32)
        assert torch.equal(out[:, 0, 0], expected)
    else:
        with pytest.raises(ValueError, match="mask has %d frames but the shot has %d" % (k, n)):
            _frames(m, n, "Node", "mask")


@given(st.integers(0, 12), st.integers(0, 40), st.integers(0, 40))
def test_dilate_grows_a_point_by_px_in_every_direction_and_no_further(px, y, x):
    m = torch.zeros(1, 41, 41)
    m[0, y, x] = 1
    out = _dilate(m, px)
    assert (out >= m).all()
    ys, xs = torch.nonzero(out[0] > 0, as_tuple=True)
    # straight out: exactly px (clipped by the frame); diagonals: within px of the point, by the octagon
    assert int(ys.min()) == max(0, y - px) and int(ys.max()) == min(40, y + px)
    assert int(xs.min()) == max(0, x - px) and int(xs.max()) == min(40, x + px)
    d = torch.sqrt((ys - y).float() ** 2 + (xs - x).float() ** 2)
    # the octagon's corner sits at (px, s) for the square's half side s = round(0.4142 px)
    assert float(d.max()) <= (px ** 2 + (0.4142 * px + 0.5) ** 2) ** 0.5 + 1e-6


@given(st.integers(0, 40), st.integers(1, 60), st.integers(1, 60), st.integers(0, 2 ** 31 - 1))
def test_max_square_matches_one_square_max_pool(r, h, w, seed):
    # radii larger than the frame included: the ring around a small region crop is often wider than the crop
    x = torch.rand(1, 1, h, w, generator=torch.Generator().manual_seed(seed))
    assert torch.equal(_max_square(x, r), torch.nn.functional.max_pool2d(x, 2 * r + 1, 1, r))


@given(st.integers(1, 6))
def test_dilate_by_more_covers_dilate_by_less(px):
    m = (torch.rand(1, 32, 32, generator=torch.Generator().manual_seed(px)) > 0.97).float()
    assert (_dilate(m, px) >= _dilate(m, px - 1)).all()


def test_pyproject_dependencies_match_requirements():
    tomllib = pytest.importorskip("tomllib")
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = [
        line.split("#", 1)[0].strip()
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert pyproject["project"]["dependencies"] == reqs

def test_black_median_keeps_near_black_noise_dark():
    from filmcomp.look import MatchFilmLook

    # Most of this night shot is black, including the median.
    ramp = torch.cat((torch.zeros(800), torch.linspace(0, 1, 200)))
    lut, _ = _tone_lut(ramp, ramp)
    x = torch.tensor([[0., 0., 0.], [0., 0., 6. / 255], [0., 5. / 255, 0.]])
    out = MatchFilmLook._grade(x, lut, 1.0)
    assert torch.allclose(out, x, atol=1e-6)


def test_lift_black_without_amplifying_color_noise():
    from filmcomp.look import MatchFilmLook, _luma, _map_luma

    render = torch.linspace(0, 1, 10000)
    lut, _ = _tone_lut(0.08 + render * 0.8, render)
    x = torch.tensor([[0., 0., 0.], [0., 0., 6. / 255], [0.9, 0.95, 1.]])
    out = MatchFilmLook._grade(x, lut, 1.0)
    assert out[0, 0] > 0.07
    assert torch.allclose(out[0], out[0, 0].expand(3))
    assert (out[1, 2] - out[1, 0]) <= 6.01 / 255
    assert torch.allclose(_luma(out), _map_luma(_luma(x), lut), atol=1e-6)
    assert torch.equal(MatchFilmLook._grade(x, lut, 0.0), x)
    assert torch.allclose(MatchFilmLook._grade(x, lut, 0.5), (x + out) / 2)


def test_flat_render_avoids_noise_stretch():
    grid = torch.linspace(0, 1, 1024)
    lut, _ = _tone_lut(grid, torch.zeros_like(grid))
    assert torch.equal(lut, grid)
