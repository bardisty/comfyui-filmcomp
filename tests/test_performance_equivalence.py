"""Mathematical equivalence and edge-case tests for fast vectorized/separable implementations."""
import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from filmcomp import camera, composite, grain, look, matte, ops, optics, plate


def _naive_diamond(x, d):
    for _ in range(d):
        x = torch.maximum(F.max_pool2d(x, (1, 3), stride=1, padding=(0, 1)),
                          F.max_pool2d(x, (3, 1), stride=1, padding=(1, 0)))
    return x


@pytest.mark.parametrize("r", [0, 1, 2, 3, 7, 15, 25, 64])
def test_max_square_exact_vs_max_pool2d(r):
    g = torch.Generator().manual_seed(10 + r)
    x = torch.randn(2, 3, 41, 53, generator=g)
    got = ops._max_square(x, r)
    if r == 0:
        expected = x
    else:
        expected = F.max_pool2d(F.pad(x, (r, r, r, r), value=float("-inf")), 2 * r + 1, stride=1)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("px", [0, 1, 3, 8, 17, 35, 60])
@pytest.mark.parametrize("continuous", [False, True])
def test_dilate_exact_vs_iterative_diamond(px, continuous):
    g = torch.Generator().manual_seed(20 + px)
    m = torch.rand(2, 48, 56, generator=g) if continuous else (torch.rand(2, 48, 56, generator=g) > 0.92).float()
    got = ops._dilate(m, px)
    if px == 0:
        expected = m
    else:
        s = int(round(px * 0.4142))
        d = px - s
        x = m[:, None]
        if s > 0:
            x = F.max_pool2d(F.pad(x, (s, s, s, s), value=float("-inf")), 2 * s + 1, stride=1)
        expected = _naive_diamond(x, d)[:, 0]
    assert torch.equal(got, expected)


def test_blur_pyramid_matches_exact_and_preserves_constants():
    g = torch.Generator().manual_seed(3)
    # Smooth synthetic signal: pyramid matches exact across the whole frame (including borders).
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 256), torch.linspace(0, 1, 320), indexing="ij")
    smooth = torch.stack((
        0.5 + 0.3 * torch.sin(6 * xx) * torch.cos(5 * yy),
        0.4 + 0.25 * xx + 0.2 * yy,
        0.6 - 0.3 * torch.cos(4 * xx + 3 * yy),
    ), dim=0)[None]
    noise = torch.rand(1, 3, 256, 320, generator=g)
    for sigma in (12.0, 24.0, 48.0):
        m = min(96, int(sigma * 2))
        diff_s = (ops._blur(smooth, sigma) - ops._blur_exact(smooth, sigma)).abs()
        assert float(diff_s.max()) < 1e-2
        assert float(diff_s[..., m:-m, m:-m].max()) < 2e-3
        assert float(diff_s.mean()) < 1e-3
        # On random noise, interior away from replicate border matches exact tightly.
        got_n = ops._blur(noise, sigma)
        exact_n = ops._blur_exact(noise, sigma)
        assert float((got_n[..., m:-m, m:-m] - exact_n[..., m:-m, m:-m]).abs().max()) < 3e-3
        const = torch.full((1, 3, 256, 320), 0.37)
        assert torch.allclose(ops._blur(const, sigma), const, atol=1e-5)
    # Small images and sigma < 12 must stay bit-exact.
    small = torch.rand(1, 2, 48, 64, generator=g)
    assert torch.equal(ops._blur(small, 24.0), ops._blur_exact(small, 24.0))
    assert torch.equal(ops._blur(noise, 8.0), ops._blur_exact(noise, 8.0))


@pytest.mark.parametrize("r", [1, 4, 12])
def test_box_separable_matches_2d_avg_pool(r):
    g = torch.Generator().manual_seed(4 + r)
    x = torch.rand(2, 3, 37, 43, generator=g)
    got = composite._box(x, r)
    expected = F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)
    assert torch.allclose(got, expected, atol=1e-6)


@pytest.mark.parametrize("radius", [3, 6])
def test_guided_alpha_closed_form_matches_linalg_solve(radius):
    g = torch.Generator().manual_seed(5 + radius)
    img = torch.rand(2, 40, 48, 3, generator=g)
    p = torch.rand(2, 40, 48, generator=g)
    eps = 1e-3

    got = composite._guided_alpha(img, p, radius, eps)

    # Reference implementation using torch.linalg.solve with the same fast-guided-filter downsampling.
    I_full = img.movedim(-1, 1)
    s = 2 if radius >= 4 else 1
    h, w = p.shape[1:]
    if s > 1:
        I = F.interpolate(I_full, size=(h // s, w // s), mode="area")
        q = F.interpolate(p[:, None], size=(h // s, w // s), mode="area")
    else:
        I, q = I_full, p[:, None]
    r = max(1, radius // s)
    mI = composite._box(I, r)
    mq = composite._box(q, r)
    cI = composite._box(I * q, r) - mI * mq
    cov = torch.stack([composite._box(I[:, i:i + 1] * I[:, j:j + 1], r) - mI[:, i:i + 1] * mI[:, j:j + 1]
                       for i in range(3) for j in range(3)], 1).view(-1, 3, 3, I.shape[2], I.shape[3])
    cov = cov.permute(0, 3, 4, 1, 2) + eps * torch.eye(3)
    a = torch.linalg.solve(cov, cI.permute(0, 2, 3, 1)[..., None])[..., 0].permute(0, 3, 1, 2)
    b = mq - (a * mI).sum(1, keepdim=True)
    ma, mb = composite._box(a, r), composite._box(b, r)
    if s > 1:
        ma = F.interpolate(ma, size=(h, w), mode="bilinear", align_corners=False)
        mb = F.interpolate(mb, size=(h, w), mode="bilinear", align_corners=False)
    expected = ((ma * I_full).sum(1) + mb[:, 0]).clamp(0, 1)
    assert torch.allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("radius", [0, 1, 2, 5, 12])
def test_temporal_close_matches_max_pool1d(radius):
    g = torch.Generator().manual_seed(6 + radius)
    m = (torch.rand(11, 24, 30, generator=g) > 0.7).to(torch.uint8)
    got = composite._temporal_close(m, radius)

    def ref_max(t, r):
        if r <= 0 or t.shape[0] <= 1:
            return t
        n, h, w = t.shape
        x = t.float().permute(1, 2, 0).reshape(-1, 1, n)
        x = F.pad(x, (r, r), mode="replicate")
        return F.max_pool1d(x, 2 * r + 1, stride=1).reshape(h, w, n).permute(2, 0, 1).to(t.dtype)

    expected = 1 - ref_max(1 - ref_max(m, radius), radius)
    assert torch.equal(got, expected)


def test_nnls_and_matcher_solve_nnls_kkt_optimal():
    g = torch.Generator().manual_seed(7)
    cross = torch.rand(3, 3, 3, generator=g) + 0.5 * torch.eye(3)[None]
    want = torch.rand(3, 3, generator=g)

    # Compare _nnls against KKT optimality conditions.
    for c in range(3):
        A = cross[c]
        b = want[:, c]
        x = grain._nnls(A, b)
        grad = A.T @ (A @ x - b)
        assert (x >= -1e-7).all()
        assert (grad >= -1e-5).all()
        assert float((x * grad).abs().max()) < 1e-5

    # Compare vectorized _Matcher._solve_nnls against _nnls3_np.
    matcher = object.__new__(grain._Matcher)
    matcher.dev = torch.device("cpu")
    matcher.cross = cross
    matcher.cross_np = cross.numpy().astype(np.float64)
    P = np.zeros((3, 8, 3, 3), dtype=np.float64)
    valid = np.zeros((3, 8), dtype=bool)
    valid[:, 0] = True
    for ci in range(3):
        A = matcher.cross_np[ci]
        for mask in range(1, 8):
            cols = [i for i in range(3) if mask & (1 << i)]
            As = A[:, cols]
            if len(cols) == 1:
                denom = float(As[:, 0] @ As[:, 0])
                if denom > 1e-12:
                    P[ci, mask, cols[0], :] = As[:, 0] / denom
                    valid[ci, mask] = True
            elif np.linalg.cond(As) < 1e7:
                P[ci, mask, cols, :] = np.linalg.pinv(As)
                valid[ci, mask] = True
    matcher._nnls_P = torch.from_numpy(P.astype(np.float32))
    matcher._nnls_valid = torch.from_numpy(valid)
    matcher._ch_idx = torch.arange(3)

    got = matcher._solve_nnls(want)
    ref = torch.stack([grain._nnls(cross[c], want[:, c]) for c in range(3)])
    assert torch.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("r", [1, 20, 80])
def test_box_dilate_bin_exact_vs_max_pool2d(r):
    g = torch.Generator().manual_seed(8 + r)
    m = torch.rand(64, 72, generator=g) > 0.96
    ii = torch.zeros((65, 73), dtype=torch.int32)
    ii[1:, 1:] = m.to(torch.int32).cumsum(0).cumsum(1)
    got = grain._box_dilate_bin(ii, r)
    expected = F.max_pool2d(m[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0.5
    assert torch.equal(got, expected)


def test_piecewise_gain_matches_np_interp():
    g = torch.Generator().manual_seed(9)
    lum = torch.rand(64, 64, generator=g) * 255.0
    for levels, gains in (([40.0, 120.0, 200.0], [0.7, 1.1, 0.85]),
                          ([100.0, 100.0, 200.0], [0.8, 1.0, 1.2])):
        got = grain._piecewise_gain(lum, levels, gains)[0].numpy()
        expected = np.interp(lum.numpy(), levels, gains).astype(np.float32)
        assert np.allclose(got, expected, atol=1e-5)


def test_optics_apply_torch_matches_numpy_apply():
    g = torch.Generator().manual_seed(11)
    batch = torch.rand(2, 96, 128, 3, generator=g)
    opt = optics._Optics(red=0.9, blue=-0.7, chroma=1.6, bloom=0.09, halation=0.11, softness=0.8)
    got = optics._apply_torch(batch.movedim(-1, 1), opt).movedim(1, -1)
    expected = torch.stack([torch.from_numpy(optics._apply(batch[i].numpy(), opt)) for i in range(2)])
    # OpenCV 4's warpAffine, which the reference uses, interpolates in steps of 1/32 pixel
    limit = 2e-4 if int(cv2.__version__.split(".")[0]) >= 5 else 5e-3
    assert float((got - expected).abs().max()) < limit


@pytest.mark.parametrize("channels", [3, 1])
def test_native_frame_roi_matches_full_frame_blend(channels):
    rng = np.random.default_rng(12 + channels)
    H, W = 120, 160
    plate_img = rng.random((H, W, channels), dtype=np.float32)
    finished = rng.random((H // 2, W // 2, 3), dtype=np.float32)
    cov = np.zeros((H // 2, W // 2), dtype=np.float32)
    cov[15:45, 20:60] = 1.0
    transform = camera._pixel_scale(2.0, 2.0)

    got = camera._native_frame(plate_img, finished, cov, transform)
    assert got.shape == (H, W, 3)

    # Full-frame reference without ROI cropping.
    support = cv2.dilate((cov > 0.002).astype(np.float32), np.ones((5, 5), np.uint8))
    support = cv2.GaussianBlur(support, (5, 5), 1)
    mix = cv2.warpPerspective(support, transform, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
    rgb = cv2.resize(finished, (W, H), interpolation=cv2.INTER_CUBIC)
    base = np.repeat(plate_img, 3, axis=2) if channels == 1 else plate_img
    expected = np.clip(base + mix * (rgb - base), 0, 1)
    assert np.allclose(got, expected, atol=1e-4)


def test_mouth_in_head_and_eyes_band_match_quantile_reference():
    H, W = 100, 120
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    head = torch.zeros(3, H, W)
    # Frame 0: normal ellipse with mouth inside lower head
    head[0] = (((yy - 50) / 30) ** 2 + ((xx - 60) / 22) ** 2 <= 1).float()
    # Frame 1: normal ellipse with empty mouth -> triggers fallback ellipse
    head[1] = head[0]
    # Frame 2: tiny head (<50 px) -> passes mouth through unchanged
    head[2, 10:14, 10:14] = 1.0

    mouth = torch.zeros(3, H, W)
    mouth[0, 68:76, 52:68] = 1.0
    mouth[0, 30:38, 52:68] = 1.0  # false positive on eyes
    mouth[2, 20:25, 20:25] = 1.0

    got = matte._mouth_in_head(mouth, head)
    assert float(got[0, 30:38, 52:68].max()) == 0.0
    assert float(got[0, 68:76, 52:68].sum()) > 0.0
    assert float(got[1].sum()) > 0.0  # fallback mouth ellipse
    assert torch.equal(got[2], mouth[2])

    eyes = matte._eyes_band(head)
    assert float(eyes[0, 20 + int(0.37 * 60):20 + int(0.62 * 60) + 1].min()) == 1.0
    assert float(eyes[2].max()) == 0.0


def test_quantiles_1d_matches_torch_quantile():
    g = torch.Generator().manual_seed(13)
    x = torch.rand(5000, generator=g)
    qs = (0.005, 0.5, 0.995, 0.9995)
    got = look._quantiles_1d(x, qs)
    expected = torch.quantile(x, torch.tensor(qs)).tolist()
    assert np.allclose(got, expected, atol=1e-6)
    assert look._quantiles_1d(torch.tensor([0.42]), qs) == pytest.approx([0.42] * 4)


def test_map_pool_handles_edge_cases_and_nesting():
    assert ops._map_pool(lambda x: x * 2, []) == []
    assert ops._map_pool(lambda x: x * 2, [5]) == [10]
    assert ops._map_pool(lambda x: x * 2, range(10)) == [2 * i for i in range(10)]
    # Nested call inside a worker must fall back sequentially instead of deadlocking.
    nested = ops._map_pool(lambda x: sum(ops._map_pool(lambda y: y + x, range(4))), range(6))
    assert nested == [sum(y + x for y in range(4)) for x in range(6)]


def test_stabilize_and_restore_in_inference_mode(monkeypatch):
    monkeypatch.setattr(ops, "_POOL_WORKERS", 2)
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kwargs: args)
    frames = torch.rand(3, 16, 24, 3)
    track = {"width": 24, "height": 16, "matrices": [np.eye(3)] * len(frames)}
    with torch.inference_mode():
        stable, *_ = camera.Stabilize.execute(frames, track, camera.Stabilize.MASK_MODES[0], False)
        restored, _ = camera.RestoreCameraMove.execute(stable, track)
    torch.testing.assert_close(restored, frames)
    assert ops._map_pool(lambda _: torch.is_inference_mode_enabled(), range(3)) == [False] * 3


def test_temporal_clean_plate_locked_matches_sequential_reference(monkeypatch):
    monkeypatch.setattr(plate.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(plate.io, "NodeOutput", lambda *args, **kwargs: args)
    n, h, w = 8, 40, 48
    g = torch.Generator().manual_seed(14)
    bg = torch.rand(1, h, w, 3, generator=g) * 0.6 + 0.2
    frames = bg.repeat(n, 1, 1, 1)
    # Moving foreground bar across frames; pixel (20, 24) stays covered for all frames except 1 -> tests avail < k.
    rm = torch.zeros(n, h, w)
    for t in range(n):
        x0 = 4 + t * 4
        rm[t, 12:28, x0:x0 + 10] = 1.0
        frames[t, 12:28, x0:x0 + 10] = 0.0
    out, valid, cleanup, _ = plate.TemporalCleanPlate.execute(
        frames, rm, grow=2, frames_averaged=3, seed=7, camera="locked off",
        edge_feather=0, luma_match=0.0, subpixel_align=False,
    )
    # Recovered interior pixels should closely match the true static background.
    filled_px = (rm > 0.5) & (valid > 0.5)
    assert int(filled_px.sum()) > 100
    assert float((out - bg.expand_as(out)).abs()[filled_px].max()) < 0.02
