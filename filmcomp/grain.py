"""Film grain matching for regenerated regions.

Film Grain Match composites a regenerated region over the film and gives it grain that matches the film around it.
Generated video carries almost no grain that changes from frame to frame (its fine texture is nearly frozen), so a
region matched on per-frame grain still reads as "static". This node measures the film's grain in three sizes and its
correlation between R, G and B, measures what the render already has, and adds fresh grain every frame to make up the
difference, by default on the grain that changes between frames. Strength can be tuned by brightness and by grain size.

When measuring, the node first calibrates on a sample of frames: it picks the three tone levels from the region's
brightness, then sets the gains by brightness and by grain size so that the grain inside the region measures like the
film's grain around it. Measure once leaves the controls in Manual for tuning by eye.
"""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io
from . import measurement
from .camera import _frame_list
from .ops import REPORTING, REPORT_TIP, _edits, _frames, _longer, _map_pool, _max_square

CATEGORY = "FilmComp/Grain"
BANDS = [(0.0, 0.8), (0.8, 1.8), (1.8, 3.6)]   # fine, medium, coarse (difference-of-gaussian sigmas, px)
HIGHPASS = (0.0, 1.0)                           # what the report compares (fine grain as the eye sees it)
MAD = 1.4826
CLIP_LO, CLIP_HI = 12.0, 243.0                  # brightness (0-255) outside which the film is clipped
MEAN_ABS = 1.2533                               # mean |x| * this = std, for gaussian x
MATCH = ["moving grain (frame to frame)", "grain per frame"]
# grain per frame measures each frame on its own. Below this short side (at the scale the grain is measured at) the
# picture's shading fills the medium and coarse sizes in the flat areas, and one frame can't tell it from grain: on a
# smooth synthetic picture with a film of grain 4.0, a render of another tone range got 7.1 at 96x128, 5.2 at 128x160,
# 4.5 at 144x192 and 4.0 at 160x240. A film resized down to the render's scale keeps its shading but averages its grain
# away, so its shading weighs more, and the film's line grows with the cube root of how far it is resized down: 1.26
# times the right grain at 160 px for 1.5 times (line 183), 2.3 times at 160 px for 4 times (254), 1.9 times at 256 px
# for 8 times (320); within 3% at 480x270 for 4 times, still 14 to 21% over just past the line on square frames
PER_FRAME_MIN = 160


class _Filters:
    """Gaussian/DoG filters on [C, H, W] tensors, reflect padding, truncate 4 sigma (as scipy.ndimage)."""

    def __init__(self, dev):
        self.dev = dev
        self.k = {}
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev).view(1, 1, 3, 3)
        self._sx = sx
        self._sy = sx.transpose(2, 3).contiguous()

    def blur(self, x, sigma):
        if sigma <= 0:
            return x
        entry = self.k.get(sigma)
        if entry is None:
            r = int(4.0 * sigma + 0.5)
            t = torch.arange(-r, r + 1, dtype=torch.float32, device=self.dev)
            k = torch.exp(-0.5 * (t / sigma) ** 2)
            k = k / k.sum()
            entry = (k.view(1, 1, 1, -1), k.view(1, 1, -1, 1), r)
            self.k[sigma] = entry
        kh, kv, r = entry
        c = x.shape[0]
        y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), kh.expand(c, 1, 1, -1), groups=c)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), kv.expand(c, 1, -1, 1), groups=c)
        return y[0]

    def band(self, x, lo, hi):
        return self.blur(x, lo) - self.blur(x, hi)

    def bands(self, x):
        """All three BANDS DoGs with 3 blurs instead of 5 (reusing 0.8 and 1.8 across adjacent bands)."""
        b1 = self.blur(x, 0.8)
        b2 = self.blur(x, 1.8)
        b3 = self.blur(x, 3.6)
        return (x - b1, b1 - b2, b2 - b3)

    def bands4(self, x):
        """BANDS plus HIGHPASS (0.0, 1.0) with 4 blurs instead of 7."""
        b1 = self.blur(x, 0.8)
        b10 = self.blur(x, 1.0)
        b2 = self.blur(x, 1.8)
        b3 = self.blur(x, 3.6)
        return (x - b1, b1 - b2, b2 - b3, x - b10)

    def measurable(self, x):
        """[H, W] bool: flat and not clipped. Crushed blacks and blown whites carry no grain, so they would pull
        the estimate toward zero (in one test shot 39% of the flat pixels were crushed to 0-8)."""
        l = self.blur(x.mean(0, keepdim=True), 2.0)
        return self._flat_from_luma(l) & (l[0] > CLIP_LO) & (l[0] < CLIP_HI)

    def still(self, a, b):
        """[H, W] bool: where two neighboring frames differ by grain only. The mean absolute difference over a few
        pixels sits at the grain's typical level wherever the picture holds still; a passing car, swaying leaves or
        texture under a drifting camera push it far above that, and would otherwise be measured as coarse grain."""
        d = self.blur((a - b).abs().mean(0, keepdim=True), 2.0)[0]
        return d < 3.0 * d.flatten()[::7].median()

    def gradient(self, l):
        lp = F.pad(l[None], (1, 1, 1, 1), mode="reflect")
        return torch.hypot(F.conv2d(lp, self._sx), F.conv2d(lp, self._sy))[0, 0]

    def _flat_from_luma(self, l):
        g = self.gradient(l)
        v = g.flatten()[::7].contiguous()
        k = max(1, min(v.numel(), int(round(0.35 * (v.numel() - 1))) + 1))
        thresh = torch.kthvalue(v, k).values
        return _max_square(g[None, None], 3)[0, 0] < thresh

    def flat(self, x):
        """[H, W] bool: no edges or texture nearby (low gradient of the smoothed luma, 35th percentile)."""
        return self._flat_from_luma(self.blur(x.mean(0, keepdim=True), 2.0))


def _robust(x, m):
    """Robust per-channel std of x [C, H, W] over mask m [H, W] -> [C]."""
    v = x[:, m]
    if v.shape[1] < 64:
        return torch.zeros(x.shape[0], device=x.device)
    med = v.median(1, keepdim=True).values
    return MAD * (v - med).abs().median(1).values


def _robust_bands(bands, m):
    """Batched _robust across 3 [3, H, W] band tensors -> [3, 3] (one mask gather and two batched medians)."""
    v = torch.cat(bands, dim=0)[:, m]
    if v.shape[1] < 64:
        return torch.zeros((3, 3), device=v.device, dtype=v.dtype)
    med = v.median(1, keepdim=True).values
    return (MAD * (v - med).abs().median(1).values).view(3, 3)


def _nnls3_np(An, bn):
    """Exact 3x3 non-negative least squares in float64 on CPU (active-set over all 8 subsets of {0, 1, 2})."""
    best_x = np.zeros(3, dtype=np.float64)
    best_r = float(np.linalg.norm(bn))
    # The full solve, on A itself (LU with pivoting): solving the normal equations A.T A instead squares the condition
    # number, and on a nearly singular A left a residual of 1e-7 where the exact answer has none (#64). It competes
    # with the subsets below rather than returning early, since a nearly singular A can give a huge, inexact x
    try:
        with np.errstate(all="ignore"):
            x = np.linalg.solve(An, bn)
            r = float(np.linalg.norm(An @ x - bn))
        if np.isfinite(x).all() and (x >= 0.0).all() and r < best_r:
            best_x, best_r = x, r
    except np.linalg.LinAlgError:
        pass
    try:
        x_ls = np.maximum(np.linalg.lstsq(An, bn, rcond=None)[0], 0.0)
        if np.isfinite(x_ls).all():
            r = float(np.linalg.norm(An @ x_ls - bn))
            if r < best_r:
                best_x, best_r = x_ls, r
    except np.linalg.LinAlgError:
        pass
    for mask in range(1, 8):
        cols = [i for i in range(3) if mask & (1 << i)]
        try:
            xs = np.linalg.lstsq(An[:, cols], bn, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(xs).all() and (xs >= 0.0).all():
            cand = np.zeros(3, dtype=np.float64)
            cand[cols] = xs
            r = float(np.linalg.norm(An @ cand - bn))
            if r < best_r:
                best_x, best_r = cand, r
    return best_x


def _nnls(A, b, iters=200):
    """Small non-negative least squares, A [3,3], b [3] -> x [3] >= 0. Exact active-set on CPU float64,
    guaranteed finite and non-negative even for degenerate matrices."""
    An = A.detach().cpu().numpy().astype(np.float64)
    bn = b.detach().cpu().numpy().astype(np.float64)
    if An.shape == (3, 3) and bn.shape == (3,):
        return torch.from_numpy(_nnls3_np(An, bn)).to(device=A.device, dtype=A.dtype)
    x = torch.clamp(torch.linalg.lstsq(A, b[:, None]).solution[:, 0], min=0)
    if not torch.isfinite(x).all():
        x = torch.zeros_like(x)
    L = float(torch.linalg.matrix_norm(A, 2) ** 2) + 1e-9
    for _ in range(iters):
        x = torch.clamp(x - (A.T @ (A @ x - b)) / L, min=0)
    return x


def _box_dilate_bin(ii, r):
    """Exact binary square dilation of radius r from a 2D int32 integral image ii [H+1, W+1] -> [H, W] bool."""
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    dev = ii.device
    y = torch.arange(h, device=dev)
    x = torch.arange(w, device=dev)
    y0, y1 = (y - r).clamp_(min=0), (y + r + 1).clamp_(max=h)
    x0, x1 = (x - r).clamp_(min=0), (x + r + 1).clamp_(max=w)
    dy = ii[y1] - ii[y0]
    return (dy[:, x1] - dy[:, x0]) > 0


def _piecewise_gain(lum, levels, gains):
    """3-point piecewise linear lookup matching np.interp(lum, levels, gains), directly on lum's device."""
    l0, l1, l2 = float(levels[0]), float(levels[1]), float(levels[2])
    g0, g1, g2 = float(gains[0]), float(gains[1]), float(gains[2])
    if l0 < l1 < l2:
        t01 = ((lum - l0) / (l1 - l0)).clamp(0.0, 1.0)
        t12 = ((lum - l1) / (l2 - l1)).clamp(0.0, 1.0)
        return torch.where(lum <= l1, g0 + t01 * (g1 - g0), g1 + t12 * (g2 - g1))[None]
    return torch.from_numpy(np.interp(lum.cpu().numpy(), levels, gains).astype(np.float32)).to(lum.device)[None]


def _sinc_taps(n_in, n_out, a=6):
    """Windowed-sinc (Lanczos) resampling of n_in pixels to n_out: (source index, weight), each [n_out, taps], mirrored
    at the edges. Shrinking widens the kernel, so it also removes the detail the smaller size can't hold."""
    s = n_out / n_in
    k = min(s, 1.0)
    u = (torch.arange(n_out, dtype=torch.float64) + 0.5) / s - 0.5
    r = math.ceil(a / k)
    j = torch.floor(u)[:, None] + torch.arange(1 - r, r + 1, dtype=torch.float64)
    d = (u[:, None] - j) * k
    w = torch.sinc(d) * torch.sinc(d / a) * (d.abs() < a)
    j = j.long()
    j = torch.where(j < 0, -j - 1, j)
    j = torch.where(j >= n_in, 2 * n_in - 1 - j, j).clamp(0, n_in - 1)
    return j, (w / w.sum(1, keepdim=True)).float()


def _resample(x, taps):
    """x [C, h, w] -> [C, H, W] with the (rows, columns) taps of _sinc_taps. A side whose taps are None keeps its
    size."""
    for dim, side in ((1, taps[0]), (2, taps[1])):
        if side is None:
            continue
        j, w = side
        if x.device.type == "cpu":
            # Gather whole contiguous rows. A strided selection for every tap can
            # copy the entire source dozens of times when reducing a large scan.
            rows = x.movedim(dim, 0).contiguous()
            y = x.new_zeros((len(j), *rows.shape[1:]))
            for index, weight in zip(j.T, w.T):
                y.add_(rows.index_select(0, index).mul_(weight[:, None, None]))
            x = y.movedim(0, dim)
            continue
        y = 0
        for k in range(j.shape[1]):
            wk = w[:, k].view(-1, 1) if dim == 1 else w[:, k]
            y = y + x.index_select(dim, j[:, k]) * wk
        x = y
    return x


class _Settings:
    def __init__(self, strength, gains, levels, sizes, moving, smoothing, edge_grain):
        self.strength = float(strength)
        self.gains = np.asarray(gains, np.float32)
        self.levels = np.asarray(levels, np.float32)
        self.sizes = np.asarray(sizes, np.float32)
        self.moving = moving
        self.smoothing = smoothing
        self.edge_grain = edge_grain

    def tone_edges(self):
        e1 = (self.levels[0] + self.levels[1]) / 2
        e2 = (self.levels[1] + self.levels[2]) / 2
        return [(-1.0, e1), (e1, e2), (e2, 256.0)]


class _GrainBasis:
    """Correlated noise and band calibration shared by direct matching and reusable profiles."""

    def __init__(self, filters, corr):
        self.f, self.corr = filters, corr
        self.dev = dev = filters.dev
        # Factorize the 3x3 correlation on CPU to avoid cold cuSOLVER library load on GPU.
        chol_cpu = torch.linalg.cholesky(self.corr.cpu() + 1e-4 * torch.eye(3))
        self.chol = chol_cpu.to(dev)
        c_l = chol_cpu.tolist()
        self._c00, self._c10, self._c11 = c_l[0][0], c_l[1][0], c_l[1][1]
        self._c20, self._c21, self._c22 = c_l[2][0], c_l[2][1], c_l[2][2]
        g = torch.Generator(device=dev).manual_seed(12345)   # band normalization: fixed, independent of the seed
        pr = self.white(512, 512, g)
        pr_bands = self.f.bands(pr)
        self.unit = [b.std((1, 2)) for b in pr_bands]
        comps = [b / u[:, None, None] for b, u in zip(pr_bands, self.unit)]
        cross = torch.empty((3, 3, 3), device=dev)
        for j in range(3):
            cb = self.f.bands(comps[j])
            for bi in range(3):
                cross[:, bi, j] = cb[bi].std((1, 2)) ** 2
        self.cross = cross   # [C, band_i, comp_j]
        self.cross_np = cross.detach().cpu().numpy().astype(np.float64)
        # Precompute exact pseudoinverses for all 8 active-set subsets of each channel's 3x3 cross matrix so NNLS
        # runs directly on self.dev in one vectorized op with zero GPU-CPU syncs.
        P = np.zeros((3, 8, 3, 3), dtype=np.float64)
        valid = np.zeros((3, 8), dtype=bool)
        valid[:, 0] = True
        for ci in range(3):
            A = self.cross_np[ci]
            for mask in range(1, 8):
                cols = [i for i in range(3) if mask & (1 << i)]
                As = A[:, cols]
                if len(cols) == 1:
                    denom = float(As[:, 0] @ As[:, 0])
                    if denom > 1e-12:
                        P[ci, mask, cols[0], :] = As[:, 0] / denom
                        valid[ci, mask] = True
                else:
                    try:
                        if np.linalg.cond(As) < 1e7:
                            P[ci, mask, cols, :] = np.linalg.pinv(As)
                            valid[ci, mask] = True
                    except np.linalg.LinAlgError:
                        pass
        self._nnls_P = torch.from_numpy(P.astype(np.float32)).to(dev)
        self._nnls_valid = torch.from_numpy(valid).to(dev)
        self._ch_idx = torch.arange(3, device=dev)

    def _solve_nnls(self, want):
        """Exact 3-channel 3x3 NNLS on self.dev over all 8 active-set subsets (zero GPU-CPU syncs)."""
        b = want.T
        cands = (self._nnls_P * b[:, None, None, :]).sum(-1)
        ok = self._nnls_valid & torch.isfinite(cands).all(-1) & (cands >= -1e-7).all(-1)
        cands = cands.clamp(min=0.0)
        pred = (self.cross[:, None, :, :] * cands[:, :, None, :]).sum(-1)
        err = ((pred - b[:, None, :]) ** 2).sum(-1)
        err = torch.where(ok, err, torch.full_like(err, float("inf")))
        return cands[self._ch_idx, err.argmin(dim=1)]

    def white(self, h, w, gen):
        z = torch.randn(3, h, w, device=self.dev, generator=gen)
        z0, z1, z2 = z[0], z[1], z[2]
        return torch.stack((
            z0 * self._c00,
            z0 * self._c10 + z1 * self._c11,
            z0 * self._c20 + z1 * self._c21 + z2 * self._c22,
        ), dim=0)


class _Matcher(_GrainBasis):
    """The grain pass over a range of frames, shared by the calibration and the final render."""

    def __init__(self, film, render, region, feather, measure_ring, channel_link):
        self.dev = dev = torch.device(comfy.model_management.get_torch_device())
        self.film, self.render = film, render
        # no region: a full-frame insert. The whole render gets grain, measured on the whole film frames. The film is
        # only measured, so it can have any length and size; with a region it is blended around it, so it must match
        self.whole = self.no_region = region is None
        self.film_n = film.shape[0]
        self.n = render.shape[0] if self.whole else min(film.shape[0], render.shape[0])
        H, W = render.shape[1], render.shape[2]
        fh, fw = film.shape[1], film.shape[2]
        # A film of another size: grain keeps its size in the picture, as in Film Grain (the long sides give the
        # scale). Both are measured at the smaller scale, where both hold the grain: a larger film is resized to the
        # render's scale; a larger render is measured at the film's, and the grain made there is resized to it
        self.size, self._film_taps = (H, W), None   # the size the render's grain is measured and made at
        self.film_size = None                       # the size the film is measured at, when another than the render's
        self.film_shrink = 1.0                      # how many times the film is resized down to be measured
        if (fh, fw) != (H, W):
            if not self.whole:
                raise ValueError("Film Grain Match: film is %dx%d but render is %dx%d. Connect the frames the render "
                                 "was pasted into as film, or resize the film reference to the render's size."
                                 % (fw, fh, W, H))
            r = max(H, W) / max(fh, fw)
            if r > 1:
                self.size = (max(16, round(H / r)), max(16, round(W / r)))
                self.film_size = (fh, fw)
                self._down = [tuple(v.to(dev) for v in _sinc_taps(a, b)) for a, b in zip((H, W), self.size)]
                self._up = [tuple(v.to(dev) for v in _sinc_taps(b, a)) for a, b in zip((H, W), self.size)]
            else:
                # a side that keeps its size needs no taps (a film of the render's long edge and another shape)
                taps, self.film_size, self.film_shrink = [], tuple(max(16, round(a * r)) for a in (fh, fw)), 1 / r
                for a, b in zip((fh, fw), self.film_size):
                    taps.append(None if b == a else tuple(v.to(dev) for v in _sinc_taps(a, b)))
                self._film_taps = None if taps == [None, None] else taps
        self.scaled = self.size != (H, W)
        self.other_size = (fh, fw) != (H, W)
        reg = torch.ones((1, H, W)) if self.whole else region.float()
        if reg.shape[1:] != (H, W):
            reg = F.interpolate(reg[:, None], size=(H, W), mode="bilinear")[:, 0]
        if not self.whole and float((reg > 0.5).float().mean()) > 0.97:
            self.whole = True   # a full-frame region (e.g. a full-frame comp): measure the film on its whole frames
        self.reg = reg
        any_reg = (reg > 0.01).any(0)
        self.empty = not bool(any_reg.any())
        if self.empty:
            return
        ys = torch.nonzero(any_reg.any(1), as_tuple=False)
        xs = torch.nonzero(any_reg.any(0), as_tuple=False)
        pad = measure_ring + int(3 * feather) + 8
        self.y0, self.y1 = max(int(ys[0]) - pad, 0), min(int(ys[-1]) + pad + 1, H)
        self.x0, self.x1 = max(int(xs[0]) - pad, 0), min(int(xs[-1]) + pad + 1, W)
        self.feather, self.ring_px = feather, measure_ring
        self.f = _Filters(dev)
        self._static_reg = (reg.shape[0] == 1) or (reg.stride(0) == 0)
        self._static_masks = None
        self._cache_dev_bytes = 0
        self._cache_dev_limit = 160 << 20
        self._mask_cache = {}   # t -> (core, alpha_fp16, ring) on dev (up to budget) or cpu
        self._fo_moving = {}    # t -> fo cached from channel_link pass (for t >= 1)
        self._frame_cache = {}  # (t, moving) -> (tf, tg, sg, fo, fi)

        if channel_link < 0:   # the film's R/G/B correlation, measured on its moving grain in the ring
            acc_dt = torch.float32 if dev.type == "mps" else torch.float64
            s1 = torch.zeros(3, dtype=acc_dt, device=dev)
            s2 = torch.zeros((3, 3), dtype=acc_dt, device=dev)
            cnt_c = 0
            if min(self.n, self.film_n) > 1:
                p = self.film_frame(0)
                for t in range(1, min(21, self.n)):
                    c = self.film_frame(t)
                    m = self.f.measurable(c) & self.f.still(c, p)
                    if not self.whole:   # a full-frame insert's ring is the whole frame
                        m = self.masks(t, need_alpha=False)[2] & m
                    self._fo_moving[t] = self._store_mask(m)
                    v = self.f.band(c - p, 0.8, 1.8)[:, m]
                    nv = v.shape[1]
                    if nv > 256:
                        vf = v.to(acc_dt)
                        s1 += vf.sum(1)
                        # Avoid 3xN @ Nx3 FP64 cuBLAS GEMM (cold JIT on Blackwell) and [3, 3, N] temps.
                        for ci in range(3):
                            s2[ci] += (vf * vf[ci]).sum(1)
                        cnt_c += nv
                    p = c
            if cnt_c > 1:
                cov = (s2 - torch.outer(s1, s1) / cnt_c) / (cnt_c - 1)
                sd = cov.diag().clamp(min=1e-12).sqrt()
                self.corr = (cov / torch.outer(sd, sd)).clamp(-1.0, 1.0).float()
            else:
                self.corr = torch.eye(3, device=dev)
        else:
            self.corr = torch.full((3, 3), float(channel_link), device=dev)
            self.corr.fill_diagonal_(1.0)
        super().__init__(self.f, self.corr)

    def _store_mask(self, t):
        """Keep a cached mask tensor on self.dev while under the VRAM cache cap, otherwise spill to CPU."""
        if self.dev.type != "cpu":
            nb = t.numel() * t.element_size()
            if self._cache_dev_bytes + nb <= self._cache_dev_limit:
                self._cache_dev_bytes += nb
                return t
        return t.cpu()

    def frame(self, t, src):
        return src[t, self.y0:self.y1, self.x0:self.x1, :3].to(self.dev).permute(2, 0, 1).float() * 255

    def film_frame(self, t):
        """The film frame measured for render frame t. Past the film's end its frames run back and forth, so
        neighboring render frames always get neighboring film frames (a loop would measure its jump as grain)."""
        if t >= self.film_n:
            p = 2 * (self.film_n - 1)
            t = t % p if p else 0
            t = min(t, p - t)
        if self.film.shape[1:3] == self.render.shape[1:3]:
            return self.frame(t, self.film)
        x = self.film[t, :, :, :3].to(self.dev).permute(2, 0, 1).float() * 255
        return x if self._film_taps is None else _resample(x, self._film_taps)

    def measured(self, x):
        """A render-sized [C, H, W] tensor at the scale the grain is measured at (itself when that is the same)."""
        return _resample(x, self._down) if self.scaled else x

    def masks(self, t, need_alpha=True, need_ring=True, cache=False):
        if self._static_masks is not None:
            return self._static_masks
        if not self._static_reg:
            mc = self._mask_cache.get(t)
            if mc is not None:
                c_s, a_s, r_s = mc
                c_d = c_s if c_s.device == self.dev else c_s.to(self.dev)
                a_d = (a_s.float() if a_s.device == self.dev else a_s.to(self.dev, torch.float32)) if need_alpha else None
                if not need_ring:
                    r_d = None
                elif r_s is None:
                    r_d = torch.ones_like(c_d)
                else:
                    r_d = r_s if r_s.device == self.dev else r_s.to(self.dev)
                return c_d, a_d, r_d
        r = self.reg[min(t, self.reg.shape[0] - 1), self.y0:self.y1, self.x0:self.x1].to(self.dev)
        core = r > 0.5
        if not need_alpha and not need_ring and not self._static_reg:
            return core, None, None
        inside_b = r > 0.01
        if need_alpha or self._static_reg or cache:
            inside = inside_b.float()
            # no region: the mask is all ones, and feathering it changes nothing (and can't pad a frame smaller than
            # 4 x feather)
            alpha = (self.f.blur(inside[None], self.feather).clamp(0, 1) if self.feather > 0 and not self.no_region
                     else inside[None])
        else:
            alpha = None
        if not need_ring and not self._static_reg and not cache:
            ring = None
        elif self.whole:   # a full-frame insert measures the film on whole frames: no ring
            ring = torch.ones_like(core)
        else:
            hh, ww = inside_b.shape
            ii = torch.zeros((hh + 1, ww + 1), dtype=torch.int32, device=self.dev)
            ii[1:, 1:] = inside_b.to(torch.int32).cumsum(0).cumsum(1)
            near = _box_dilate_bin(ii, self.ring_px)
            clear = ~_box_dilate_bin(ii, 20)
            ring = near & clear
        res = (core, alpha, ring)
        if self._static_reg:
            self._static_masks = res
        elif cache and (len(self._mask_cache) + 1) * core.numel() * 4 <= (256 << 20):
            self._mask_cache[t] = (self._store_mask(core), self._store_mask(alpha.half()),
                                   None if self.whole else self._store_mask(ring))
        return res

    def run(self, frames, s, seed, out=None, stats=False, pbar=None, reuse_base_stats=None):
        """Grain the given consecutive frames with settings s. Writes into out if given. With stats, returns the
        film's grain around the region and output inside it by size and tone, plus the render's own grain:
        sums [3 kinds (film, output, render), 4 sizes (fine, medium, coarse, report high-pass), 3 tones] and pixel
        counts [3 kinds, 3 tones]."""
        f, dev = self.f, self.dev
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        size_gain = torch.tensor(s.sizes, device=dev)
        k_ema = 1.0 / max(s.smoothing, 1)
        edges = s.tone_edges()
        e1, e2 = float(edges[0][1]), float(edges[1][1])
        sums_t = torch.zeros((3, 4, 3), dtype=torch.float32, device=dev)
        cnt_t = torch.zeros((3, 3), dtype=torch.float32, device=dev)
        hh, ww = self.size if self.scaled else (self.y1 - self.y0, self.x1 - self.x0)
        ema_f = ema_g = None
        prev = None
        prev_t = None
        prev_fc = prev_g = None
        n = self.n
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        stats_scale = inv_sqrt2 if s.moving else 1.0
        do_cache = stats == "detect"
        for t in frames:
            j = t - 1 if t > 0 else min(1, n - 1)
            key = (t, s.moving)
            cached = self._frame_cache.get(key)
            core, alpha, ring = self.masks(t, need_alpha=True, need_ring=(cached is None), cache=do_cache)
            fc = self.film_frame(t)
            g = self.frame(t, self.render)
            gm = self.measured(g)   # g is what gets grain; gm is measured, at the film's scale
            need_prev_frames = (cached is None) or (stats and prev is not None and s.moving and (
                stats != "detect" or reuse_base_stats is None
            ))
            if need_prev_frames:
                if prev_t is not None and j == prev_t:
                    fp, gp = prev_fc, prev_g
                else:
                    fp = self.film_frame(j)
                    gp = self.measured(self.frame(j, self.render))
            if cached is not None:
                tf, tg, sg, fo_s, fi_s = cached
                fo = fo_s if fo_s.device == dev else fo_s.to(dev)
                fi = fi_s if fi_s.device == dev else fi_s.to(dev)
                g_bands_fi = None
            else:
                if s.moving and t in self._fo_moving:
                    fo_m = self._fo_moving[t]
                    fo = fo_m if fo_m.device == dev else fo_m.to(dev)
                else:
                    fo = f.measurable(fc) if self.whole else ring & f.measurable(fc)
                    if s.moving:
                        fo = fo & f.still(fc, fp)
                fi = f.measurable(gm) if self.scaled else core & f.measurable(gm)
                if s.moving:
                    fi = fi & f.still(gm, gp)
                if s.moving:
                    tf = _robust_bands(f.bands((fc - fp) * inv_sqrt2), fo) ** 2
                    tg = _robust_bands(f.bands((gm - gp) * inv_sqrt2), fi) ** 2
                    sg = g_bands_fi = None   # the still picture's grain isn't matched here
                else:
                    tf = _robust_bands(f.bands(fc), fo) ** 2
                    g_bands = f.bands(gm)
                    g_bands_fi = torch.cat(g_bands, dim=0)[:, fi]
                    if g_bands_fi.shape[1] < 64:
                        sg = torch.zeros((3, 3), device=dev)
                    else:
                        med = g_bands_fi.median(1, keepdim=True).values
                        sg = (MAD * (g_bands_fi - med).abs().median(1).values).view(3, 3)
                    tg = sg ** 2
                if do_cache:
                    self._frame_cache[key] = (tf, tg, sg, self._store_mask(fo), self._store_mask(fi))
            ema_f = tf if ema_f is None else (1 - k_ema) * ema_f + k_ema * tf
            ema_g = tg if ema_g is None else (1 - k_ema) * ema_g + k_ema * tg
            want = (ema_f - ema_g).clamp(min=0) * (size_gain ** 2)[:, None]        # [band, C]
            w = self.white(hh, ww, gen)
            w2 = self.white(hh, ww, gen) if s.edge_grain else None
            if w2 is not None and not self.whole:
                wb = f.bands(torch.cat((w, w2), dim=0))
                wc = [b[:3] / u[:, None, None] for b, u in zip(wb, self.unit)]
                wc2 = [b[3:] / u[:, None, None] for b, u in zip(wb, self.unit)]
            else:
                wc = [b / u[:, None, None] for b, u in zip(f.bands(w), self.unit)]
                wc2 = None
            amps = self._solve_nnls(want)                                          # [C, band]

            def mix(parts, amp):
                s_ = amp.clamp(min=0).sqrt()
                return parts[0] * s_[:, 0, None, None] + parts[1] * s_[:, 1, None, None] + parts[2] * s_[:, 2, None, None]

            for _ in range(2):   # measure what the grain adds and rescale, per size and channel
                added_noise = mix(wc, amps)
                if sg is None:
                    # moving grain: the render's own moving grain is noise, so the two add up, and the added grain is
                    # measured alone. Measured on top of the still picture, the picture's own detail swamped it on
                    # small frames, and the grain was scaled up to 4 times
                    v = torch.cat(f.bands(added_noise), dim=0)[:, fi]
                elif g_bands_fi is not None:
                    v = g_bands_fi + torch.cat(f.bands(added_noise), dim=0)[:, fi]
                else:
                    v = torch.cat(f.bands(gm + added_noise), dim=0)[:, fi]
                if v.shape[1] < 64:
                    break   # no flat render pixels to measure on (e.g. all near black): keep the solved amounts
                med = v.median(1, keepdim=True).values
                got = (MAD * (v - med).abs().median(1).values).view(3, 3)
                added = (got ** 2 - (0 if sg is None else sg ** 2)).clamp(min=1e-6)
                amps = amps * (want / added).clamp(0, 4).T
            lum = f.blur(g.mean(0, keepdim=True), 3)[0]
            noise = _resample(mix(wc, amps), self._up) if self.scaled else mix(wc, amps)
            # as in Film Grain, 3 std of grain fits between each pixel and black or white: grain clipped there would
            # lift blacks and dull whites. Only pixels near black or white get less grain
            head = torch.minimum(g, 255 - g).clamp(min=0) / (3 * noise.std((1, 2)).clamp(min=1e-6)[:, None, None])
            kmap = torch.minimum(_piecewise_gain(lum, s.levels, s.gains) * s.strength, head)
            g2 = g + noise * kmap
            # a film of another size only measures: the full-frame insert is all render
            comp = g2 if self.other_size else fc * (1 - alpha) + g2 * alpha
            if wc2 is not None:
                comp = comp + mix(wc2, amps) * kmap * (2 * alpha * (1 - alpha)).clamp(0, 1).sqrt()
            cm = comp   # output, as measured: at the film's scale
            if stats and self.scaled:
                cm, lum = self.measured(comp), f.blur(gm.mean(0, keepdim=True), 3)[0]
            if stats and prev is not None:
                # compare grain within the same brightness range, since grain strength depends on brightness
                if stats == "report":
                    # Report only uses HIGHPASS (band index 3) on film (0) and output (1).
                    items = (
                        (0, (fc - fp) if s.moving else fc, f.blur(fc.mean(0, keepdim=True), 3)[0], fo),
                        (1, (cm - prev) if s.moving else cm, f.blur(cm.mean(0, keepdim=True), 3)[0], fi),
                    )
                    for kind, x, l_, m_ in items:
                        y = x.mean(0, keepdim=True) * stats_scale
                        hp = f.band(y, *HIGHPASS)[0].abs().reshape(-1)
                        tm = torch.stack((m_ & (l_ < e1), m_ & (l_ >= e1) & (l_ < e2), m_ & (l_ >= e2)), 0).reshape(3, -1)
                        cnt_t[kind] += tm.sum(1)
                        sums_t[kind, 3] += (hp[None] * tm).sum(1)
                elif stats == "detect":
                    # Calibration only uses BANDS (0..2); film (0) and render (2) are invariant across rounds.
                    if reuse_base_stats is None:
                        items = (
                            (0, (fc - fp) if s.moving else fc, f.blur(fc.mean(0, keepdim=True), 3)[0], fo),
                            (1, (cm - prev) if s.moving else cm, f.blur(cm.mean(0, keepdim=True), 3)[0], fi),
                            (2, (gm - gp) if s.moving else gm, lum, fi),
                        )
                    else:
                        items = (
                            (1, (cm - prev) if s.moving else cm, f.blur(cm.mean(0, keepdim=True), 3)[0], fi),
                        )
                    for kind, x, l_, m_ in items:
                        y = x.mean(0, keepdim=True) * stats_scale
                        b3 = torch.stack([b[0].abs() for b in f.bands(y)], 0).reshape(3, -1)
                        tm = torch.stack((m_ & (l_ < e1), m_ & (l_ >= e1) & (l_ < e2), m_ & (l_ >= e2)), 0).reshape(3, -1)
                        cnt_t[kind] += tm.sum(1)
                        for ti in range(3):
                            sums_t[kind, :3, ti] += (b3 * tm[ti]).sum(1)
                else:
                    if s.moving:
                        srcs = ((fc - fp), (cm - prev), (gm - gp))
                    else:
                        srcs = (fc, cm, gm)
                    tones = (f.blur(fc.mean(0, keepdim=True), 3)[0], f.blur(cm.mean(0, keepdim=True), 3)[0], lum)
                    where = (fo, fi, fi)
                    for kind, (x, l_, m_) in enumerate(zip(srcs, tones, where)):
                        y = x.mean(0, keepdim=True) * stats_scale
                        b4 = torch.stack([b[0].abs() for b in f.bands4(y)], 0).reshape(4, -1)
                        tm = torch.stack((m_ & (l_ < e1), m_ & (l_ >= e1) & (l_ < e2), m_ & (l_ >= e2)), 0).reshape(3, -1)
                        cnt_t[kind] += tm.sum(1)
                        for ti in range(3):
                            sums_t[kind, :, ti] += (b4 * tm[ti]).sum(1)
            prev = cm
            prev_t = t
            prev_fc, prev_g = fc, gm
            if out is not None:
                out[t, self.y0:self.y1, self.x0:self.x1, :3] = (comp / 255).clamp(0, 1).permute(1, 2, 0).to(
                    out.device, out.dtype)
            if pbar is not None:
                pbar.update(1)
        sums = sums_t.cpu().numpy().astype(np.float64)
        cnt = cnt_t.cpu().numpy().astype(np.float64)
        if reuse_base_stats is not None:
            base_sums, base_cnt = reuse_base_stats
            sums[0], sums[2] = base_sums[0], base_sums[2]
            cnt[0], cnt[2] = base_cnt[0], base_cnt[2]
        return sums, cnt

    def region_tones(self, frames):
        """Brightness (0-255) of the render inside the region core over the given frames, subsampled."""
        vals = []
        for t in frames:
            core, _, _ = self.masks(t, need_alpha=False, need_ring=False)
            lum = self.f.blur(self.frame(t, self.render).mean(0, keepdim=True), 3)[0]
            vals.append(lum[core][::17])
        return torch.cat(vals).float().cpu().numpy() if vals else np.zeros(0, np.float32)


def _sample_frames(n, per=12, windows=3):
    """A few runs of consecutive frames spread over the clip (moving grain needs neighbors)."""
    if n <= per * windows:
        return [list(range(n))]
    starts = np.linspace(0, n - per, windows).round().astype(int)
    return [list(range(a, a + per)) for a in starts]


DETECT_ROUNDS = 3


def _detect(m, base, seed, rounds=DETECT_ROUNDS, min_px=500, pbar=None):
    """Calibrate tone levels, gains by brightness and by grain size. Returns (settings, notes). A tone counts as measured
    with at least min_px flat pixels per frame in both the film and the region: a bright ring around a dark region
    otherwise calibrates on a few hundred pixels of edges."""
    runs = _sample_frames(m.n)
    measured = sum(len(r) - 1 for r in runs)   # the first frame of each run has no neighbor to compare
    tones = m.region_tones([t for r in runs for t in r[::3]])
    notes = []
    if measured == 0 or (base.moving and m.film_n < 2):
        return base, ["it needs at least 2 frames to measure the grain that moves (connect the whole shot)"]
    if tones.size < 200:
        return base, ["the region is too small to measure (connect a larger region)"]
    lv = np.percentile(tones, [15, 50, 85])
    gap = 25.0   # keep the three levels apart so each tone has room to be measured
    lv[1] = np.clip(lv[1], gap + 5, 250 - gap)
    lv[0] = min(lv[0], lv[1] - gap)
    lv[2] = max(lv[2], lv[1] + gap)
    lv = np.clip(lv.round(), 0, 255)
    s = _Settings(1.0, [1.0, 1.0, 1.0], lv, [1.0, 1.0, 1.0], base.moving, base.smoothing, base.edge_grain)
    base_stats = [None] * len(runs)
    for rnd in range(rounds):
        sums, cnt = np.zeros((3, 4, 3)), np.zeros((3, 3))
        for ri, r in enumerate(runs):
            a, b = m.run(r, s, seed, stats="detect", pbar=pbar, reuse_base_stats=base_stats[ri])
            if base_stats[ri] is None:
                base_stats[ri] = (a.copy(), b.copy())
            sums += a
            cnt += b
        ok = (cnt[0] >= max(min_px * measured, 1)) & (cnt[1] >= max(min_px * measured, 1))   # tones measured in both film and output
        if not ok.any():
            notes.append("no brightness range has enough flat pixels in both the film and the region (widen "
                         "measure_ring)")
            return base, notes
        mean = sums[:, :3] / np.maximum(cnt[:, None, :], 1)      # [kind, size, tone]
        film, output, own = mean[0], mean[1], mean[2]
        # the grain we add sits on top of the render's own; correct the added part only
        need = np.sqrt(np.maximum(film ** 2 - own ** 2, 0.0))
        have = np.sqrt(np.maximum(output ** 2 - own ** 2, 1e-4))
        lr = np.log(np.clip(need / have, 0.25, 4.0))              # [size, tone]
        # fit log ratio = size term + tone term over the measured tones; size terms average to zero
        cols = np.flatnonzero(ok)
        size_t = lr[:, cols].mean(1) - lr[:, cols].mean()
        tone_t = np.full(3, np.nan)
        tone_t[cols] = (lr[:, cols] - size_t[:, None]).mean(0)
        tone_t = np.interp(np.arange(3), cols, tone_t[cols])     # unmeasured tones follow their neighbors
        s.sizes = np.clip(s.sizes * np.exp(size_t), 0.1, 4.0).astype(np.float32)
        s.gains = np.clip(s.gains * np.exp(tone_t), 0.1, 4.0).astype(np.float32)
    names = ("darks", "mid-tones", "highlights")
    missing = [names[k] for k in range(3) if not ok[k]]
    if missing:
        notes.append("auto: too few flat pixels to measure %s; their gain follows the nearest measured tone"
                     % " and ".join(missing))
    return s, notes


def _tone_line(name, fv, ov):
    """A report line for one tone. The percentage comes from the numbers as shown, so equal numbers read the same."""
    fv, ov = round(fv, 2), round(ov, 2)
    if not (fv > 0 and math.isfinite(fv) and math.isfinite(ov)):   # film 0.00 in this tone (or not a number)
        return "  %-10s film %.2f  output %.2f" % (name, fv, ov)
    return "  %-10s film %.2f  output %.2f  (%+d%%)" % (name, fv, ov, round((ov / fv - 1) * 100))


def _left_out(film, render, region, feather):
    """Frames where the render was edited outside the region, such as by an earlier repair. The output takes everything
    there from the film. A raw render differs from the film all over, and then the region is what picks the part to keep,
    so a frame counts only where most of the picture outside the region is still the film: within one level of it on at
    least half of the pixels. On the bundled clips that is under 5% of a raw render and over 95% of restored film."""
    reach = 2 * int(3 * feather) + 9        # past the soft edge
    grown = {}

    def outside(t):
        mask = region[t].float().cpu().numpy() > 0.01
        return cv2.dilate(mask.astype(np.uint8), np.ones((reach, reach), np.uint8)) == 0

    if region.shape[0] == 1 or region.stride(0) == 0:
        grown[0] = outside(0)

    def one(t):
        free = grown[0] if grown else outside(t)
        a, b = (np.ascontiguousarray(x[t, ..., :3].float().cpu().numpy()) for x in (film, render))
        if not (free & _edits(a, b)).any():
            return False
        return bool((~_edits(a, b, levels=1))[free].mean() >= 0.5)

    return [t for t, left_out in enumerate(_map_pool(one, range(region.shape[0]))) if left_out]


class FilmGrainMatch(io.ComfyNode):
    MATCH = MATCH

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompGrainMatch",
            display_name="FilmComp: Film Grain Match",
            search_aliases=["filmcomp", "grain", "film grain", "noise match", "add grain", "regrain"],
            category=CATEGORY,
            **REPORTING,
            description="Composites a regenerated region over the film (soft edge) and gives it grain that matches the "
                        "film around it. Measures the film's grain in three sizes (fine, medium, coarse), how it is "
                        "correlated between R, G and B, and what the render already has, then adds fresh grain every "
                        "frame to make up the difference. Generated video's own texture barely changes between frames, "
                        "so match the moving grain (default) or it reads as static. Automatic fits the gains and tone "
                        "levels to each shot. Choose Measure once to get a starting point for manual tuning.",
            inputs=[
                io.Image.Input("film", tooltip="With a region mask, this image supplies the background outside it. "
                                              "Use the composited plate here to preserve earlier repairs and shadows. "
                                              "For a full-frame insert, connect the original grain reference."),
                io.Image.Input("render", tooltip="The footage with the regenerated region pasted in (same size as film), "
                                                 "e.g. from Paste Crop. Without a region, any size."),
                io.Mask.Input("region", optional=True,
                              tooltip="Where the render replaces the film (one frame or one per frame). The core "
                                      "(> 0.5) is where the render's grain is measured. Leave it unconnected for a "
                                      "full-frame insert: every render frame gets grain, measured on the whole film "
                                      "frames (connect the original shot as film, or any shot from the same film, of "
                                      "any length and size)."),
                measurement.mode_input(),
                io.Float.Input("feather", default=10.0, min=0.0, max=100.0, step=0.5,
                               tooltip="Softness of the region's edge, px."),
                io.Float.Input("strength", default=1.0, min=0.0, max=4.0, step=0.01,
                               tooltip="Overall strength of the added grain (1 = matched to the film)."),
                io.Float.Input("dark_gain", default=1.0, min=0.0, max=4.0, step=0.01,
                               tooltip="Strength in dark areas (around dark_level)."),
                io.Float.Input("mid_gain", default=1.0, min=0.0, max=4.0, step=0.01,
                               tooltip="Strength in mid-tones (around mid_level)."),
                io.Float.Input("bright_gain", default=1.0, min=0.0, max=4.0, step=0.01,
                               tooltip="Strength in bright areas (around bright_level)."),
                io.Int.Input("dark_level", default=85, min=0, max=255, tooltip="Brightness (0-255) where dark_gain applies."),
                io.Int.Input("mid_level", default=130, min=0, max=255, tooltip="Brightness where mid_gain applies."),
                io.Int.Input("bright_level", default=170, min=0, max=255, tooltip="Brightness where bright_gain applies."),
                io.Float.Input("fine", default=1.0, min=0.0, max=4.0, step=0.01, tooltip="Strength of the finest grain (~1 px)."),
                io.Float.Input("medium", default=1.0, min=0.0, max=4.0, step=0.01, tooltip="Strength of medium grain (~2 px)."),
                io.Float.Input("coarse", default=1.0, min=0.0, max=4.0, step=0.01, tooltip="Strength of coarse grain (~4 px)."),
                io.Combo.Input("match", options=cls.MATCH, default=cls.MATCH[0],
                               tooltip="moving grain: match what changes between frames (what you see as live grain). "
                                       "grain per frame: match the grain within each frame (counts frozen texture)."),
                io.Float.Input("channel_link", default=-1.0, min=-1.0, max=1.0, step=0.01,
                               tooltip="How strongly the grain is shared between R, G and B. -1 = measure it from the "
                                       "film (recommended); 0 = independent channels; 1 = colorless grain."),
                io.Int.Input("smoothing", default=5, min=1, max=48,
                             tooltip="Frames the grain measurements are averaged over (steadier strength)."),
                io.Boolean.Input("edge_grain", default=True,
                                 tooltip="Add grain back along the soft edge, where film and render grain partly cancel."),
                io.Int.Input("measure_ring", default=200, min=20, max=2000,
                             tooltip="The film's grain is measured in a ring this wide (px) around the region, by brightness. "
                                     "Widen it when the region is much darker or brighter than its surroundings, "
                                     "such as a dark sign against the sky."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the added grain."),
                measurement.state_input(),
            ],
            outputs=[io.Image.Output(display_name="composite", tooltip="The film with the render in the region, and matching grain."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)],
        )

    @classmethod
    def fingerprint_inputs(cls, auto_detect=False, measurement_state=None, **kwargs):
        return measurement.fingerprint(auto_detect, measurement_state)

    @classmethod
    def execute(cls, film, render, auto_detect, feather, strength, dark_gain, mid_gain, bright_gain,
                dark_level, mid_level, bright_level, fine, medium, coarse, match, channel_link, smoothing, edge_grain,
                measure_ring, seed, region=None, measurement_state=None) -> io.NodeOutput:
        # Fingerprint a single mask only once, before broadcasting it over a long shot.
        longer = _longer(max(film.shape[0], render.shape[0]), region=region)
        masks = _frames(region, min(film.shape[0], render.shape[0]), "Film Grain Match", "region")
        m = _Matcher(film, render, masks, feather, measure_ring, channel_link)
        if m.empty:
            return io.NodeOutput(film[:m.n], "empty region: nothing to do",
                                 ui={"text": ("The region mask is empty: nothing to do.",)})
        s = _Settings(strength, [dark_gain, mid_gain, bright_gain], [dark_level, mid_level, bright_level],
                      [fine, medium, coarse], match == MATCH[0], smoothing, edge_grain)
        controls = dict(strength=strength, dark_gain=dark_gain, mid_gain=mid_gain, bright_gain=bright_gain,
                        dark_level=dark_level, mid_level=mid_level, bright_level=bright_level,
                        fine=fine, medium=medium, coarse=coarse)
        run = measurement.Measurement(auto_detect, measurement_state, controls, film=film, render=render, region=region,
                                      feather=feather, measure_ring=measure_ring, channel_link=channel_link, match=match,
                                      smoothing=smoothing, edge_grain=edge_grain, seed=seed)
        notes, detected = [], None
        calib = DETECT_ROUNDS * sum(len(r) for r in _sample_frames(m.n)) if run.measure else 0
        pbar = comfy.utils.ProgressBar(calib + m.n)
        if run.measure:
            measured, notes = _detect(m, s, seed, pbar=pbar)
        failed = run.measure and measured is s
        if failed:
            notes = ["WARNING: Could not measure the film. Using the current values because %s." % ". ".join(notes)]
        elif run.measure:
            s = measured
            detected = {"strength": round(s.strength, 2),
                        "dark_gain": round(float(s.gains[0]), 2), "mid_gain": round(float(s.gains[1]), 2),
                        "bright_gain": round(float(s.gains[2]), 2), "dark_level": int(s.levels[0]),
                        "mid_level": int(s.levels[1]), "bright_level": int(s.levels[2]),
                        "fine": round(float(s.sizes[0]), 2), "medium": round(float(s.sizes[1]), 2),
                        "coarse": round(float(s.sizes[2]), 2)}
            # render with the rounded values that the widgets will show, so a re-run reproduces this output
            s = _Settings(detected["strength"], [detected[k] for k in ("dark_gain", "mid_gain", "bright_gain")],
                          [detected[k] for k in ("dark_level", "mid_level", "bright_level")],
                          [detected[k] for k in ("fine", "medium", "coarse")], s.moving, s.smoothing, s.edge_grain)
        same = film.shape[0] >= m.n and film.shape[1:3] == render.shape[1:3]
        out = (film if same else render)[:m.n].clone()
        sums, cnt = m.run(range(m.n), s, seed, out=out, stats="report", pbar=pbar)

        if min(m.n, m.film_n) < 2:
            lines = ["Film Grain Match (%s)" % match]
            if match == MATCH[0]:
                lines.insert(0, "WARNING: moving grain is measured between frames, and there is only one, so no grain "
                                "was added. Connect two or more frames, or set match to grain per frame.")
        else:
            lines = ["Film Grain Match (%s), R/G/B correlation %s"
                     % (match, [round(float(v), 2) for v in m.corr[[0, 0, 1], [1, 2, 2]]])]
        if failed:
            lines.insert(0, notes[0])
        # the sizes the grain is measured at, each with its line: the render (at the film's scale when it is larger) or
        # the box around the region, and a film of another size at the render's scale
        shrink = round(m.film_shrink, 1)
        sizes = [("the render" if m.whole else "the area around the region",
                  m.size if m.scaled else (m.y1 - m.y0, m.x1 - m.x0), PER_FRAME_MIN,
                  " (at the film's scale)" if m.scaled else "")]
        if m.film_size is not None:   # listed first, so it is named when it is as far under its line as the render
            if shrink > 1:
                sizes.insert(0, ("the film", m.film_size, round(PER_FRAME_MIN * m.film_shrink ** (1 / 3)),
                                 ", resized down %g times" % shrink))
            else:   # a film the render's size or within a few percent of it: named at its own size
                sizes.insert(0, ("the film", tuple(film.shape[1:3]), PER_FRAME_MIN, ""))
        under = [v for v in sizes if min(v[1]) < v[2]]
        if not s.moving and under:
            what, (mh, mw), limit, resized = min(under, key=lambda v: min(v[1]) / v[2])
            lines.insert(0, "WARNING: grain per frame can't be measured well here: %s is measured at %dx%d%s, under %d "
                            "pixels on its short side. At that size the picture's shading can look like grain, so the "
                            "grain added may be too strong, too weak or none.%s"
                            % (what, mw, mh, resized, limit, " Set match to moving grain, which is measured between "
                               "frames." if min(m.n, m.film_n) > 1 else ""))
        if detected:
            lines.append("Measured levels %d/%d/%d, gains %.2f/%.2f/%.2f, sizes %.2f/%.2f/%.2f"
                         % (*s.levels, *s.gains, *s.sizes))
            lines += notes
        lines.append("Brightness grain (mean abs, 0-255), %s, same tones:"
                     % ("film frames vs output" if m.whole else "film around the region vs output inside"))
        for k, name in enumerate(("darks", "mid-tones", "highlights")):
            if cnt[0, k] > 1000 and cnt[1, k] > 1000:
                fv, ov = sums[0, 3, k] / cnt[0, k] * MEAN_ABS, sums[1, 3, k] / cnt[1, k] * MEAN_ABS
                lines.append(_tone_line(name, fv, ov))
            else:
                lines.append("  %-10s too few flat pixels in this tone to compare" % name)
        if film.shape[1:3] != render.shape[1:3]:
            lines.append("The film is %dx%d and the render %dx%d: the grain was matched at the smaller scale, so it "
                         "keeps its size in the picture." % (film.shape[2], film.shape[1], render.shape[2],
                                                             render.shape[1]))
        if m.n > m.film_n > 1:
            lines.append("The film has %d frames and the render %d: past the film's end, its frames are measured "
                         "back and forth." % (m.film_n, m.n))
        lines.append("These numbers are a guide: check by eye, ideally on the encoded video.")
        lines += longer
        left_out = _left_out(film, render, m.reg, feather) if region is not None and not m.whole else []
        if left_out:
            lines.insert(0, "WARNING: render also differs from film outside region, on %d of %d frames (%s). That is left "
                         "out, because everything outside region comes from film. To keep an earlier repair, connect the "
                         "frames that have it to film too." % (len(left_out), m.n, _frame_list(left_out)))
        if m.n < render.shape[0]:
            lines.insert(0, "WARNING: render has %d frames but film only %d, so the output stops at frame %d. "
                         "Connect a film reference at least as long as the render."
                         % (render.shape[0], film.shape[0], m.n))
        text, ui_out = run.result(lines, detected)
        return io.NodeOutput(out, text, ui=ui_out)


NODES = [FilmGrainMatch]
