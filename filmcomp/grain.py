"""Film grain matching for regenerated regions.

Film Grain Match composites a regenerated region over the film and gives it grain that matches the film around it.
Generated video carries almost no grain that changes from frame to frame (its fine texture is nearly frozen), so a
region matched on per-frame grain still reads as "static". This node measures the film's grain in three sizes and its
correlation between R, G and B, measures what the render already has, and adds fresh grain every frame to make up the
difference, by default on the grain that changes between frames. Strength can be tuned by brightness and by grain size.

With auto_detect on, the node first calibrates on a sample of frames: it picks the three tone levels from the region's
brightness, then sets the gains by brightness and by grain size so that the grain inside the region measures like the
film's grain around it. The frontend writes the detected values back into the node's widgets and switches
auto_detect off, so they become the starting point for tuning by eye.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io
from .ops import REPORTING, _frames, _max_square

CATEGORY = "FilmComp/Grain"
BANDS = [(0.0, 0.8), (0.8, 1.8), (1.8, 3.6)]   # fine, medium, coarse (difference-of-gaussian sigmas, px)
HIGHPASS = (0.0, 1.0)                           # what the report compares (fine grain as the eye sees it)
MAD = 1.4826
CLIP_LO, CLIP_HI = 12.0, 243.0                  # brightness (0-255) outside which the film is clipped
MEAN_ABS = 1.2533                               # mean |x| * this = std, for gaussian x
MATCH = ["moving grain (frame to frame)", "grain per frame"]


class _Filters:
    """Gaussian/DoG filters on [C, H, W] tensors, reflect padding, truncate 4 sigma (as scipy.ndimage)."""

    def __init__(self, dev):
        self.dev = dev
        self.k = {}

    def blur(self, x, sigma):
        if sigma <= 0:
            return x
        if sigma not in self.k:
            r = int(4.0 * sigma + 0.5)
            t = torch.arange(-r, r + 1, dtype=torch.float32, device=self.dev)
            k = torch.exp(-0.5 * (t / sigma) ** 2)
            self.k[sigma] = (k / k.sum(), r)
        k, r = self.k[sigma]
        c = x.shape[0]
        y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
        return y[0]

    def band(self, x, lo, hi):
        return self.blur(x, lo) - self.blur(x, hi)

    def measurable(self, x):
        """[H, W] bool: flat and not clipped. Crushed blacks and blown whites carry no grain, so they would pull
        the estimate toward zero (in one test shot 39% of the flat pixels were crushed to 0-8)."""
        l = self.blur(x.mean(0, keepdim=True), 2.0)[0]
        return self.flat(x) & (l > CLIP_LO) & (l < CLIP_HI)

    def still(self, a, b):
        """[H, W] bool: where two neighboring frames differ by grain only. The mean absolute difference over a few
        pixels sits at the grain's typical level wherever the picture holds still; a passing car, swaying leaves or
        texture under a drifting camera push it far above that, and would otherwise be measured as coarse grain."""
        d = self.blur((a - b).abs().mean(0, keepdim=True), 2.0)[0]
        return d < 3.0 * d.flatten()[::7].median()

    def flat(self, x):
        """[H, W] bool: no edges or texture nearby (low gradient of the smoothed luma, 35th percentile)."""
        l = self.blur(x.mean(0, keepdim=True), 2.0)[None]
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self.dev).view(1, 1, 3, 3)
        lp = F.pad(l, (1, 1, 1, 1), mode="reflect")
        g = torch.hypot(F.conv2d(lp, sx), F.conv2d(lp, sx.transpose(2, 3)))[0, 0]
        return F.max_pool2d(g[None, None], 7, 1, 3)[0, 0] < torch.quantile(g.flatten()[::7], 0.35)


def _robust(x, m):
    """Robust per-channel std of x [C, H, W] over mask m [H, W] -> [C]."""
    v = x[:, m]
    if v.shape[1] < 64:
        return torch.zeros(x.shape[0], device=x.device)
    med = v.median(1, keepdim=True).values
    return MAD * (v - med).abs().median(1).values


def _nnls(A, b, iters=200):
    """Small non-negative least squares (projected gradient), A [3,3], b [3] -> x [3] >= 0. Starts from the clamped
    least-squares solution, or from zero if that isn't finite (a degenerate A), so the result is never NaN."""
    x = torch.clamp(torch.linalg.lstsq(A, b[:, None]).solution[:, 0], min=0)
    if not torch.isfinite(x).all():
        x = torch.zeros_like(x)
    L = float(torch.linalg.matrix_norm(A, 2) ** 2) + 1e-9
    for _ in range(iters):
        x = torch.clamp(x - (A.T @ (A @ x - b)) / L, min=0)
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


class _Matcher:
    """The grain pass over a range of frames, shared by the calibration and the final render."""

    def __init__(self, film, render, region, feather, measure_ring, channel_link):
        self.dev = dev = comfy.model_management.get_torch_device()
        self.film, self.render = film, render
        self.n = min(film.shape[0], render.shape[0])
        H, W = film.shape[1], film.shape[2]
        if tuple(render.shape[1:3]) != (H, W):
            raise ValueError("Film Grain Match: film is %dx%d but render is %dx%d. Connect the frames the render was "
                             "pasted into as film, or resize the film reference to the render's size."
                             % (W, H, render.shape[2], render.shape[1]))
        # no region: a full-frame insert. The whole render gets grain, measured on the whole film frames
        self.whole = region is None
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
        ys, xs = torch.nonzero(any_reg, as_tuple=True)   # work on the region's box plus the measuring ring
        pad = measure_ring + int(3 * feather) + 8
        self.y0, self.y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H)
        self.x0, self.x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
        self.feather, self.ring_px = feather, measure_ring
        self.f = _Filters(dev)

        if channel_link < 0:   # the film's R/G/B correlation, measured on its moving grain in the ring
            acc = []
            for t in range(1, min(21, self.n)):
                _, _, ring = self.masks(t)
                c, p = self.frame(t, film), self.frame(t - 1, film)
                m = ring & self.f.measurable(c) & self.f.still(c, p)
                if int(m.sum()) > 256:
                    acc.append(self.f.band(c - p, 0.8, 1.8)[:, m])
            self.corr = torch.corrcoef(torch.cat(acc, 1)) if acc else torch.eye(3, device=dev)
        else:
            self.corr = torch.full((3, 3), float(channel_link), device=dev)
            self.corr.fill_diagonal_(1.0)
        self.chol = torch.linalg.cholesky(self.corr + 1e-4 * torch.eye(3, device=dev))
        g = torch.Generator(device=dev).manual_seed(12345)   # band normalization: fixed, independent of the seed
        pr = self.white(512, 512, g)
        self.unit = [self.f.band(pr, lo, hi).std((1, 2)) for lo, hi in BANDS]
        comps = [self.f.band(pr, lo, hi) / u[:, None, None] for (lo, hi), u in zip(BANDS, self.unit)]
        self.cross = torch.tensor([[[float(self.f.band(comps[j], lo, hi)[c].std() ** 2) for j in range(3)]
                                    for lo, hi in BANDS] for c in range(3)], device=dev)   # [C, band_i, comp_j]

    def frame(self, t, src):
        return src[t, self.y0:self.y1, self.x0:self.x1, :3].to(self.dev).permute(2, 0, 1).float() * 255

    def masks(self, t):
        r = self.reg[min(t, self.reg.shape[0] - 1), self.y0:self.y1, self.x0:self.x1].to(self.dev)
        core = r > 0.5
        inside = (r > 0.01).float()
        alpha = self.f.blur(inside[None], self.feather).clamp(0, 1) if self.feather > 0 else inside[None]
        if self.whole:   # a full-frame insert measures the film on whole frames: no ring
            return core, alpha, torch.ones_like(core)
        near = _max_square(inside[None, None], self.ring_px)[0, 0] > 0.5
        clear = _max_square(inside[None, None], 20)[0, 0] < 0.5
        return core, alpha, near & clear

    def white(self, h, w, gen):
        return torch.einsum("ij,jhw->ihw", self.chol, torch.randn(3, h, w, device=self.dev, generator=gen))

    def run(self, frames, s, seed, out=None, stats=False, pbar=None):
        """Grain the given consecutive frames with settings s. Writes into out if given. With stats, returns the
        film's grain around the region and ours inside it by size and tone, plus the render's own grain:
        sums [3 kinds (film, ours, render), 4 sizes (fine, medium, coarse, report high-pass), 3 tones] and pixel
        counts [3 kinds, 3 tones]."""
        f, dev = self.f, self.dev
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        size_gain = torch.tensor(s.sizes, device=dev)
        k_ema = 1.0 / max(s.smoothing, 1)
        edges = s.tone_edges()
        sums = np.zeros((3, 4, 3))
        cnt = np.zeros((3, 3))
        hh, ww = self.y1 - self.y0, self.x1 - self.x0
        ema_f = ema_g = None
        prev = None
        n = self.n
        for t in frames:
            j = t - 1 if t > 0 else min(1, n - 1)
            core, alpha, ring = self.masks(t)
            fc, fp = self.frame(t, self.film), self.frame(j, self.film)
            g, gp = self.frame(t, self.render), self.frame(j, self.render)
            fo = ring & f.measurable(fc)
            fi = core & f.measurable(g)
            if s.moving:
                fo, fi = fo & f.still(fc, fp), fi & f.still(g, gp)
            if s.moving:
                tf = torch.stack([_robust(f.band((fc - fp) / math.sqrt(2), lo, hi), fo) for lo, hi in BANDS]) ** 2
                tg = torch.stack([_robust(f.band((g - gp) / math.sqrt(2), lo, hi), fi) for lo, hi in BANDS]) ** 2
            else:
                tf = torch.stack([_robust(f.band(fc, lo, hi), fo) for lo, hi in BANDS]) ** 2
                tg = torch.stack([_robust(f.band(g, lo, hi), fi) for lo, hi in BANDS]) ** 2
            ema_f = tf if ema_f is None else (1 - k_ema) * ema_f + k_ema * tf
            ema_g = tg if ema_g is None else (1 - k_ema) * ema_g + k_ema * tg
            sg = torch.stack([_robust(f.band(g, lo, hi), fi) for lo, hi in BANDS])
            want = (ema_f - ema_g).clamp(min=0) * (size_gain ** 2)[:, None]        # [band, C]
            w = self.white(hh, ww, gen)
            wc = [f.band(w, lo, hi) / u[:, None, None] for (lo, hi), u in zip(BANDS, self.unit)]
            amps = torch.stack([_nnls(self.cross[c], want[:, c]) for c in range(3)])  # [C, band]

            def mix(parts, amp):
                s_ = amp.clamp(min=0).sqrt()
                return sum(parts[k] * s_[:, k, None, None] for k in range(3))

            for _ in range(2):   # measure what the grain adds and rescale, per size and channel
                got = torch.stack([_robust(f.band(g + mix(wc, amps), lo, hi), fi) for lo, hi in BANDS])
                added = (got ** 2 - sg ** 2).clamp(min=1e-6)
                amps = amps * (want / added).clamp(0, 4).T
            lum = f.blur(g.mean(0, keepdim=True), 3)[0]
            kmap = torch.from_numpy(np.interp(lum.cpu().numpy(), s.levels, s.gains).astype(np.float32)).to(dev)[None]
            kmap = kmap * s.strength
            g2 = g + mix(wc, amps) * kmap
            comp = fc * (1 - alpha) + g2 * alpha
            if s.edge_grain:
                w2 = self.white(hh, ww, gen)
                wc2 = [f.band(w2, lo, hi) / u[:, None, None] for (lo, hi), u in zip(BANDS, self.unit)]
                comp = comp + mix(wc2, amps) * kmap * (2 * alpha * (1 - alpha)).clamp(0, 1).sqrt()
            if stats and prev is not None:
                # compare grain within the same brightness range, since grain strength depends on brightness
                if s.moving:
                    srcs = ((fc - fp), (comp - prev), (g - gp))
                else:
                    srcs = (fc, comp, g)
                tones = (f.blur(fc.mean(0, keepdim=True), 3)[0], f.blur(comp.mean(0, keepdim=True), 3)[0], lum)
                where = (fo, fi, fi)
                for kind, (x, l_, m_) in enumerate(zip(srcs, tones, where)):
                    y = x.mean(0, keepdim=True) / (math.sqrt(2) if s.moving else 1.0)
                    bands = [f.band(y, lo, hi)[0].abs() for lo, hi in (*BANDS, HIGHPASS)]
                    for k, (a_, b_) in enumerate(edges):
                        m = m_ & (l_ >= a_) & (l_ < b_)
                        cnt[kind, k] += int(m.sum())
                        for b, v in enumerate(bands):
                            sums[kind, b, k] += float(v[m].sum())
            prev = comp
            if out is not None:
                out[t, self.y0:self.y1, self.x0:self.x1, :3] = (comp / 255).clamp(0, 1).permute(1, 2, 0).to(
                    out.device, out.dtype)
            if pbar is not None:
                pbar.update(1)
        return sums, cnt

    def region_tones(self, frames):
        """Brightness (0-255) of the render inside the region core over the given frames, subsampled."""
        vals = []
        for t in frames:
            core, _, _ = self.masks(t)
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
    if measured == 0:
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
    for _ in range(rounds):
        sums, cnt = np.zeros((3, 4, 3)), np.zeros((3, 3))
        for r in runs:
            a, b = m.run(r, s, seed, stats=True, pbar=pbar)
            sums += a
            cnt += b
        ok = (cnt[0] >= max(min_px * measured, 1)) & (cnt[1] >= max(min_px * measured, 1))   # tones measured in both film and ours
        if not ok.any():
            notes.append("no brightness range has enough flat pixels in both the film and the region (widen "
                         "measure_ring)")
            return base, notes
        mean = sums[:, :3] / np.maximum(cnt[:, None, :], 1)      # [kind, size, tone]
        film, ours, own = mean[0], mean[1], mean[2]
        # the grain we add sits on top of the render's own; correct the added part only
        need = np.sqrt(np.maximum(film ** 2 - own ** 2, 0.0))
        have = np.sqrt(np.maximum(ours ** 2 - own ** 2, 1e-4))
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
                        "so match the moving grain (default) or it reads as static. Turn on auto_detect to measure a "
                        "starting point for the gains and tone levels, then tune by eye; the report shows film vs ours.",
            inputs=[
                io.Image.Input("film", tooltip="With a region mask, this image supplies the background outside it. "
                                              "Use the composited plate here to preserve earlier repairs and shadows. "
                                              "For a full-frame insert, connect the original grain reference."),
                io.Image.Input("render", tooltip="The footage with the regenerated region pasted in (same size), e.g. "
                                                 "from Paste Crop."),
                io.Mask.Input("region", optional=True,
                              tooltip="Where the render replaces the film (one frame or one per frame). The core "
                                      "(> 0.5) is where the render's grain is measured. Leave it unconnected for a "
                                      "full-frame insert: the whole render gets grain, measured on the whole film "
                                      "frames (connect the original shot as film, or any shot from the same film that "
                                      "is at least as long as the render: the output has the shorter length)."),
                io.Boolean.Input("auto_detect", default=True,
                                 tooltip="Measure the film and set strength, the three gains, the three levels and "
                                         "fine/medium/coarse so the region's grain matches the film around it. The "
                                         "detected values are written into this node and auto_detect switches off, "
                                         "so you can fine-tune from there. Turn it on again to re-detect (for "
                                         "example after changing the render or the region)."),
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
            ],
            outputs=[io.Image.Output(display_name="composite"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
        )

    @classmethod
    def fingerprint_inputs(cls, auto_detect=False, **kwargs):
        # with auto_detect on, always run: a cached result would skip writing the detected values into the node
        return float("nan") if auto_detect else None

    @classmethod
    def execute(cls, film, render, auto_detect, feather, strength, dark_gain, mid_gain, bright_gain,
                dark_level, mid_level, bright_level, fine, medium, coarse, match, channel_link, smoothing, edge_grain,
                measure_ring, seed, region=None) -> io.NodeOutput:
        region = _frames(region, min(film.shape[0], render.shape[0]), "Film Grain Match", "region")
        m = _Matcher(film, render, region, feather, measure_ring, channel_link)
        if m.empty:
            return io.NodeOutput(film[:m.n], "empty region: nothing to do",
                                 ui={"text": ("The region mask is empty: nothing to do.",)})
        s = _Settings(strength, [dark_gain, mid_gain, bright_gain], [dark_level, mid_level, bright_level],
                      [fine, medium, coarse], match == MATCH[0], smoothing, edge_grain)
        notes, detected = [], None
        calib = DETECT_ROUNDS * sum(len(r) for r in _sample_frames(m.n)) if auto_detect else 0
        pbar = comfy.utils.ProgressBar(calib + m.n)
        if auto_detect:
            measured, notes = _detect(m, s, seed, pbar=pbar)
        failed = auto_detect and measured is s
        if failed:
            # nothing measured: keep auto_detect on, so the next run (e.g. with a wider measure_ring) tries again
            notes = ["WARNING: auto_detect could not measure the film: %s. The current values were used, and "
                     "auto_detect stays on for the next run." % "; ".join(notes)]
        elif auto_detect:
            s = measured
            detected = {"auto_detect": False, "strength": round(s.strength, 2),
                        "dark_gain": round(float(s.gains[0]), 2), "mid_gain": round(float(s.gains[1]), 2),
                        "bright_gain": round(float(s.gains[2]), 2), "dark_level": int(s.levels[0]),
                        "mid_level": int(s.levels[1]), "bright_level": int(s.levels[2]),
                        "fine": round(float(s.sizes[0]), 2), "medium": round(float(s.sizes[1]), 2),
                        "coarse": round(float(s.sizes[2]), 2)}
            # render with the rounded values that the widgets will show, so a re-run reproduces this output
            s = _Settings(detected["strength"], [detected[k] for k in ("dark_gain", "mid_gain", "bright_gain")],
                          [detected[k] for k in ("dark_level", "mid_level", "bright_level")],
                          [detected[k] for k in ("fine", "medium", "coarse")], s.moving, s.smoothing, s.edge_grain)
        out = film[:m.n].clone()
        sums, cnt = m.run(range(m.n), s, seed, out=out, stats=True, pbar=pbar)

        if m.n < 2:
            lines = ["Film Grain Match (%s)" % match]
            if match == MATCH[0]:
                lines.insert(0, "WARNING: moving grain is measured between frames, and there is only one, so no grain "
                                "was added. Connect two or more frames, or set match to grain per frame.")
        else:
            lines = ["Film Grain Match (%s), R/G/B correlation %s"
                     % (match, [round(float(v), 2) for v in m.corr[[0, 0, 1], [1, 2, 2]]])]
        if failed:
            lines.insert(0, notes[0])
        if detected:
            lines.append("Auto-detected: levels %d/%d/%d, gains %.2f/%.2f/%.2f, sizes %.2f/%.2f/%.2f "
                         "(written into the node; auto_detect is now off)"
                         % (*s.levels, *s.gains, *s.sizes))
            lines += notes
        lines.append("Brightness grain (mean abs, 0-255), %s, same tones:"
                     % ("film frames vs ours" if m.whole else "film around the region vs ours inside"))
        for k, name in enumerate(("darks", "mid-tones", "highlights")):
            if cnt[0, k] > 1000 and cnt[1, k] > 1000:
                fv, ov = sums[0, 3, k] / cnt[0, k] * MEAN_ABS, sums[1, 3, k] / cnt[1, k] * MEAN_ABS
                lines.append("  %-10s film %.2f  ours %.2f  (%+.0f%%)" % (name, fv, ov, (ov / fv - 1) * 100))
            else:
                lines.append("  %-10s too few flat pixels in this tone to compare" % name)
        lines.append("These numbers are a guide: check by eye, ideally on the encoded video.")
        if render.shape[0] > film.shape[0]:
            lines.insert(0, "WARNING: render has %d frames but film only %d, so the output stops at frame %d. "
                         "Connect a film reference at least as long as the render."
                         % (render.shape[0], film.shape[0], m.n))
        text = "\n".join(lines)
        ui_out = {"text": (text,)}
        if detected:
            ui_out["filmcomp_detected"] = (detected,)
        return io.NodeOutput(out, text, ui=ui_out)


NODES = [FilmGrainMatch]
