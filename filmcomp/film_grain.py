"""Film Grain: add film grain to a finished shot when there is no film to match it to.

Grain is made fresh for every frame on the GPU: white noise shaped by its spectrum in one FFT, P(nu) = (1 + (nu/nu0)^2)^-q
with nu in cycles per mm of film. Working in film units makes grain size and strength follow the gauge and the
resolution together: a 16 mm frame scanned at 4K shows the same grain as at 1080p, just sampled finer. Each grain spans
more pixels, each pixel averages fewer grains and so varies more, and both look the same once shown at the same size.

Each color channel gets grain that is partly shared with the other two (most film grain is colorless once scanned)
and partly its own, a little coarser. Its strength follows the brightness of the picture under it (strongest in the
mid-tones, weaker toward black and white) and is capped pixel by pixel where the picture nears black or white, so
clamping to 0-1 cannot lift the blacks.

One preset is fitted to the scanned 16 mm film in example_workflows/media using frame differences on flat, still areas.
The other presets are creative starting points. Apply grain last so later blurring and resizing won't smear it.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from .grain import BANDS, HIGHPASS, MEAN_ABS, _Filters
from .ops import REPORTING, _blur, _frames, _longer, _mask_resize

CATEGORY = "FilmComp/Grain"
LUMA = (0.2126, 0.7152, 0.0722)
P_REF = 5e-3            # mm of film per pixel that a stock's sigma is given at (16 mm scanned about 2K wide)
PAD = 32                # least px of extra noise around the frame, so the FFT's wrap-around never joins opposite edges
MAX_PAD = 512           # most (coarse grain at 4K needs a few correlation lengths, which can be hundreds of px)
MIN_MEASURE = 32        # px: smaller frames are too small for the moving-grain measurement's filters
WARN_GRAIN = 0.7        # input moving grain (mean abs, 0-255) above which the report warns: scanned film measures
                        # 0.8-1.4 in example_workflows/media, generated video's codec noise 0.25-0.5
CUT = (24.0, 12.0, 4.0) # a frame pair whose median luma change (0-255) is over 24, or over 12 and 4x the clip's
                        # median, is a cut, not one shot: within a shot example_workflows/media measures 1.7-8.3, cuts 54-86

# Width of film the picture spans, mm (full aperture; Super 35 for 35 mm, 5-perf for 65 mm).
GAUGES = {"8 mm": 4.5, "Super 8": 5.79, "16 mm": 10.26, "Super 16": 12.52, "35 mm": 24.89, "65 mm": 52.48}

# sigma: grain std (0-1) of each channel before its gain, at the tone peak, at P_REF. nu0 (cycles/mm), q: the spectrum. rho: share of the grain
# that R, G and B have in common. chroma_scale: how much coarser each channel's own grain is. gains: R, G, B strength.
# tone: (peak, width, floor) of the strength by brightness. gauge: the gauge "from stock" picks.
STOCKS = {
    # fitted to example_workflows/media traffic, freeway_sign, paris_carriage and nyhavn_cyclists (Prelinger 16 mm color
    # prints, 1950 and 1959; 1024 px H.264, so the finest grain and some color grain are already lost)
    "16 mm color, 1950s (measured)": dict(sigma=0.0110, nu0=14.5, q=1.6, rho=0.80, chroma_scale=2.0,
                                         gains=(1.04, 0.95, 1.01), tone=(0.44, 0.26, 0.35), gauge="16 mm"),
    # Creative presets. Keep the original six names and positions for saved workflows.
    "color negative, fine grain": dict(sigma=0.0055, nu0=26.0, q=1.5, rho=0.70, chroma_scale=1.6,
                                       gains=(1.0, 0.92, 1.12), tone=(0.45, 0.28, 0.45), gauge="35 mm"),
    "color negative, fast": dict(sigma=0.0085, nu0=18.0, q=1.5, rho=0.70, chroma_scale=1.6,
                                 gains=(1.0, 0.92, 1.15), tone=(0.45, 0.28, 0.45), gauge="35 mm"),
    "color reversal": dict(sigma=0.0075, nu0=20.0, q=1.6, rho=0.78, chroma_scale=1.8,
                           gains=(1.02, 0.96, 1.05), tone=(0.32, 0.24, 0.30), gauge="16 mm"),
    "black-and-white, fine grain": dict(sigma=0.0070, nu0=24.0, q=1.5, rho=1.0, chroma_scale=1.0,
                                        gains=(1.0, 1.0, 1.0), tone=(0.55, 0.30, 0.45), gauge="35 mm"),
    "black-and-white, fast": dict(sigma=0.0130, nu0=16.0, q=1.5, rho=1.0, chroma_scale=1.0,
                                  gains=(1.0, 1.0, 1.0), tone=(0.55, 0.30, 0.50), gauge="35 mm"),
    # Each gauge has a starting point with its own spectrum and response to brightness.
    "65 mm color, fine grain": dict(sigma=0.0045, nu0=30.0, q=1.4, rho=0.84, chroma_scale=1.4,
                                    gains=(1.00, 0.96, 1.04), tone=(0.48, 0.25, 0.25), gauge="65 mm"),
    "35 mm color, pushed": dict(sigma=0.0140, nu0=12.0, q=1.5, rho=0.58, chroma_scale=2.2,
                                gains=(1.04, 0.87, 1.18), tone=(0.28, 0.25, 0.38), gauge="35 mm"),
    "Super 16 color, documentary": dict(sigma=0.0095, nu0=19.0, q=1.5, rho=0.76, chroma_scale=1.7,
                                        gains=(1.00, 0.94, 1.06), tone=(0.47, 0.30, 0.38), gauge="Super 16"),
    "16 mm black-and-white, newsreel": dict(sigma=0.0150, nu0=13.0, q=1.6, rho=1.0, chroma_scale=1.0,
                                            gains=(1.0, 1.0, 1.0), tone=(0.58, 0.26, 0.38), gauge="16 mm"),
    "Super 8 color, home movie": dict(sigma=0.0135, nu0=15.0, q=1.7, rho=0.73, chroma_scale=1.9,
                                      gains=(1.04, 0.94, 1.09), tone=(0.36, 0.24, 0.28), gauge="Super 8"),
    "8 mm black-and-white, reversal": dict(sigma=0.0175, nu0=11.0, q=1.8, rho=1.0, chroma_scale=1.0,
                                           gains=(1.0, 1.0, 1.0), tone=(0.34, 0.21, 0.24), gauge="8 mm"),
}
FROM_STOCK = "from stock"
STOCK_TIP = ("Try 65 mm for subtle texture, pushed 35 mm for grain in shadows or Super 8 for a coarse home movie. "
             "Black-and-white presets add neutral grain and preserve the picture's color. "
             "Only the 1950s preset was measured from the example scans.")


def _fast_len(n):
    """Smallest 5-smooth number >= n (fast FFT sizes)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _freq(h, w, dev="cpu"):
    """|f| in cycles/px on the full [h, w] FFT grid."""
    fy = torch.fft.fftfreq(h, device=dev)
    fx = torch.fft.fftfreq(w, device=dev)
    return torch.hypot(fy[:, None], fx[None])


def _shape(f, p, nu0, q):
    """Per-pixel power spectrum of grain sampled at p mm/px, up to a constant: P(f/p) / p^2 (finer sampling averages
    fewer grains in each pixel, so each pixel varies more)."""
    return (1 + (f / (nu0 * p)) ** 2) ** -q / (p * p)


def _var(p, nu0, q, n=256):
    """Per-pixel grain variance at p mm/px, up to the same constant (the spectrum over a fixed grid)."""
    return float(_shape(_freq(n, n, "cpu").double(), p, nu0, q).mean())


def _pixel_std(stock, p, size):
    """Grain std (0-1) of each channel before its gain, at the tone peak, for this sampling. size scales the grain in
    the picture without changing its strength at the reference sampling (elsewhere it stays about the same)."""
    nu0 = stock["nu0"] / size
    return stock["sigma"] * math.sqrt(_var(p, nu0, stock["q"]) / _var(P_REF, nu0, stock["q"]))


def _filter(hp, wp, p, nu0, q, dev):
    """rfft2 filter [hp, wp//2+1] that turns unit white noise into unit-variance grain with this spectrum (no DC, so
    the frame's mean never flickers). Made in float64 on the CPU (Apple's MPS has no float64), used in float32."""
    fy = torch.fft.fftfreq(hp, dtype=torch.float64)
    fx = torch.fft.rfftfreq(wp, dtype=torch.float64)
    s = _shape(torch.hypot(fy[:, None], fx[None]), p, nu0, q)
    s[0, 0] = 0
    # Compute exact full-spectrum mean from the half-spectrum using Hermitian symmetry weights.
    w_col = torch.full((wp // 2 + 1,), 2.0, dtype=torch.float64)
    w_col[0] = 1.0
    if wp % 2 == 0:
        w_col[-1] = 1.0
    mean = (s * w_col).sum() / (hp * wp)
    s = s / mean
    return s.sqrt().float().to(dev)


def _band_shares(p, nu0, q, n=256):
    """How the grain's variance splits over Film Grain Match's fine/medium/coarse sizes and anything coarser (the bands
    overlap a little, so this is each band's variance as a share of their sum). On a fixed grid, like _var."""
    f = _freq(n, n).double()
    s = _shape(f, p, nu0, q)
    s[0, 0] = 0
    g = lambda sig: torch.exp(-2 * math.pi ** 2 * sig * sig * f * f)
    parts = [float((s * (g(lo) - g(hi)) ** 2).sum()) for lo, hi in BANDS] + [float((s * g(BANDS[-1][1]) ** 2).sum())]
    return [v / sum(parts) for v in parts]


class _Grain:
    """Grain for one shot size and one set of settings."""

    def __init__(self, stock, h, w, gauge_mm, size, color, dev):
        self.dev, self.h, self.w = dev, h, w
        self.p = gauge_mm / max(h, w)
        self.stock = stock
        self.nu0 = stock["nu0"] / size
        # pad by about a correlation length of the coarsest field (the per-channel grain, chroma_scale coarser)
        coarse = self.nu0 / (stock["chroma_scale"] if stock["rho"] < 1 else 1.0) * self.p     # cycles/px
        self.pad = int(min(MAX_PAD, max(PAD, math.ceil(1.0 / coarse))))
        self.hp, self.wp = _fast_len(h + self.pad), _fast_len(w + self.pad)
        self.std = _pixel_std(stock, self.p, size)
        self.rho = float(min(1.0, max(0.0, 1 - color * (1 - stock["rho"]))))
        self.mono = self.rho > 0.9999
        luma = _filter(self.hp, self.wp, self.p, self.nu0, stock["q"], dev)
        if self.mono:
            self.filt = luma[None]
        else:
            chroma = _filter(self.hp, self.wp, self.p, self.nu0 / stock["chroma_scale"], stock["q"], dev)
            self.filt = torch.stack([luma, chroma, chroma, chroma])
        # the channels' different strengths are color too: color 0 evens them out, so the grain is fully colorless
        gains = torch.tensor(stock["gains"], dtype=torch.float32, device=dev)
        self.gains = (gains.mean() + color * (gains - gains.mean())).clamp(min=0)
        self.luma = torch.tensor(LUMA, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    def noise(self, frames, seed):
        """[B, 3, h, w] grain for these frame indices, unit-ish std per channel times the channel gains. Each frame
        has its own generator, so a frame's grain does not depend on how the shot is split into chunks."""
        k = self.filt.shape[0]
        w = torch.empty((len(frames), k, self.hp, self.wp), device=self.dev)
        for i, t in enumerate(frames):
            gen = torch.Generator(device=self.dev).manual_seed((int(seed) * 1000003 + int(t)) % (2 ** 63))
            w[i] = torch.randn((k, self.hp, self.wp), generator=gen, device=self.dev)
        n = torch.fft.irfft2(torch.fft.rfft2(w) * self.filt, s=(self.hp, self.wp))[..., : self.h, : self.w]
        if self.mono:
            n = n.expand(-1, 3, -1, -1)
        else:
            n = math.sqrt(self.rho) * n[:, :1] + math.sqrt(1 - self.rho) * n[:, 1:]
        return n * self.gains[None, :, None, None]

    def amount(self, x, strength, shadows, highlights):
        """[B, 3, h, w] picture (0-1) -> grain std per pixel and channel: the stock's strength by the smoothed
        brightness (worked out at 1/4 size, since it only changes slowly), capped pixel by pixel so 3 std fits between
        the channel's value and black or white. The cap is per pixel so it only touches pixels that are themselves near
        black or white: a black pixel next to a bright one gets no grain, and the bright one keeps all of its own."""
        v0, wd, fl = self.stock["tone"]
        k = 4 if min(self.h, self.w) >= 64 else 1
        lum = (x * self.luma).sum(1, keepdim=True)
        lum = _blur(F.avg_pool2d(lum, k, ceil_mode=True), 2.0 / k)
        g = fl + (1 - fl) * torch.exp(-((lum - v0) ** 2) / (2 * wd * wd))
        g = g * (1 + (shadows - 1) * ((v0 - lum) / v0).clamp(0, 1)
                 + (highlights - 1) * ((lum - v0) / (1 - v0)).clamp(0, 1))
        if k > 1:
            g = F.interpolate(g, size=(self.h, self.w), mode="bilinear", align_corners=False)
        head = torch.minimum(x, 1 - x).clamp(min=0) / 3 / self.gains[None, :, None, None]
        return torch.minimum((strength * self.std) * g, head)


def _chunk(hp, wp):
    """Frames per GPU batch for noise of padded size hp x wp: about 12 M noise pixels (4 fields) at a time."""
    return int(max(1, min(16, 12_000_000 // (hp * wp))))


def stock_grain(stock, h, w, dev, gauge=FROM_STOCK, size=1.0, color=1.0):
    st = STOCKS[stock]
    gname = st["gauge"] if gauge == FROM_STOCK else gauge
    return _Grain(st, h, w, GAUGES[gname], size, color, dev), gname


def add_grain(images, grain, seed, strength, shadows, highlights, mask=None, chunk=None, pbar=None, *, inplace=False,
              offset=0):
    """Add grain to RGB in chunks. Only reuse storage for a private batch, as in Finish Shot."""
    n = images.shape[0]
    out = images[..., :3] if inplace else torch.empty_like(images[..., :3])
    step = chunk or _chunk(grain.hp, grain.wp)
    for s in range(0, n, step):
        e = min(n, s + step)
        x = images[s:e, ..., :3].to(grain.dev).float()
        a = grain.amount(x.movedim(-1, 1), strength, shadows, highlights)
        if mask is not None:
            a = a * mask[s:e].to(grain.dev).float().clamp(0, 1)[:, None]
        noise = grain.noise(range(offset + s, offset + e), seed)
        y = torch.addcmul(x, noise.movedim(1, -1), a.movedim(1, -1)).clamp_(0, 1)
        out[s:e] = y.to(out.device, out.dtype)
        if pbar is not None:
            pbar.update(e - s)
    return out


def _moving_grain(before, after, dev, mask=None, pairs=8):
    """Moving grain (mean abs of the frame-to-frame high-pass, 0-255, as Film Grain Match reports it) in darks,
    mid-tones and highlights, before and after, on the same flat, still pixels (where the mask is on in both frames,
    if given). Frames identical to the one before (a held still) count as still everywhere, and a pair that spans a
    cut is left out. -> [2, 3] (nan: too few pixels)."""
    f = _Filters(dev)
    n = before.shape[0]
    ts = sorted(set(np.linspace(1, n - 1, min(pairs, n - 1)).round().astype(int).tolist()))
    change_t, sums_list, cnt_list = [], [], []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    prev_t = None
    prev_a = prev_c = None
    for t in ts:
        a = before[t, ..., :3].to(dev).float().movedim(-1, 0) * 255
        b = prev_a if prev_t == t - 1 else before[t - 1, ..., :3].to(dev).float().movedim(-1, 0) * 255
        c = after[t, ..., :3].to(dev).float().movedim(-1, 0) * 255
        d = prev_c if prev_t == t - 1 else after[t - 1, ..., :3].to(dev).float().movedim(-1, 0) * 255
        prev_t, prev_a, prev_c = t, a, c
        change_t.append((a - b).mean(0).abs().flatten()[::7].median())
        m = f.measurable(a) & (f.still(a, b) | (a == b).all(0))
        if mask is not None:
            m = m & (mask[t].to(dev) > 0) & (mask[t - 1].to(dev) > 0)
        lum = f.blur(a.mean(0, keepdim=True), 3)[0]
        tm = torch.stack((m & (lum < 85), m & (lum >= 85) & (lum < 170), m & (lum >= 170)), 0).reshape(3, -1)
        diffs = torch.stack((((a - b) * inv_sqrt2).mean(0), ((c - d) * inv_sqrt2).mean(0)), dim=0)
        hps = f.band(diffs, *HIGHPASS).abs().reshape(2, -1)
        # Sum per tone bin without cuBLAS GEMM (avoids cold cuBLASLt JIT on small-M x huge-K shapes).
        sums_list.append(torch.stack([(hps * tm[k]).sum(1) for k in range(3)], dim=1))
        cnt_list.append(tm.sum(1))
    change = torch.stack(change_t).cpu().tolist()
    sums_all = torch.stack(sums_list).cpu().numpy().astype(np.float64)
    cnt_all = torch.stack(cnt_list).cpu().numpy().astype(np.float64)
    top, floor, times = CUT
    typical = float(np.median(change))
    keep = [i for i, c in enumerate(change) if not (c > top or (c > floor and c > times * typical))]
    sums = sums_all[keep].sum(0) if keep else np.zeros((2, 3))
    cnt = cnt_all[keep].sum(0) if keep else np.zeros(3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 2000, sums / cnt * MEAN_ABS, np.nan)


def _report(stock, gname, g, strength, mg):
    """The node's report lines. mg: _moving_grain's [2, 3] result, or None when it wasn't measured."""
    sd = 255 * strength * g.std
    gauge = f"Gauge {gname}"
    if gname != g.stock["gauge"]:
        gauge += f" (overrides {g.stock['gauge']})"
    lines = [f"Film Grain: {stock}", f"{gauge}, {g.p * 1000:.1f} µm of film per pixel at {g.w}x{g.h}",
             "Grain std at the stock's peak tone (0-255): %.2f; R/G/B %s; shared between channels %.0f%%"
             % (sd, "/".join("%.2f" % (sd * float(v)) for v in g.gains), 100 * g.rho)]
    shares = _band_shares(g.p, g.nu0, g.stock["q"])
    lines.append("Grain by size: fine (< 0.8 px) %.0f%%, medium %.0f%%, coarse %.0f%%, coarser %.0f%%"
                 % tuple(100 * v for v in shares))
    if shares[0] > 0.25:
        lines.append("Fine grain survives ProRes 422 HQ and x264 crf 10, but x264 crf 18 loses a good part of it and "
                     "NVENC at its defaults nearly all: judge the grain on the encoded master.")
    if mg is None:
        lines.append("Moving grain is not measured (it needs two or more frames of at least %d px)." % MIN_MEASURE)
        return lines
    lines.append("Moving grain (mean abs, 0-255, as Film Grain Match reports it), input -> output:")
    for k, name in enumerate(("darks", "mid-tones", "highlights")):
        if np.isnan(mg[0, k]):
            lines.append("  %-10s too few flat pixels in this tone to measure" % name)
        else:
            lines.append("  %-10s %.2f -> %.2f" % (name, mg[0, k], mg[1, k]))
    have = mg[0][~np.isnan(mg[0])]
    if len(have) and have.max() >= WARN_GRAIN:
        lines.insert(0, "WARNING: the input already has moving grain of up to %.2f, about as much as scanned film. "
                        "If it is already grainy, this doubles the grain; Film Grain Match with a film reference "
                        "adds only what is missing." % have.max())
    return lines


class FilmGrain(io.ComfyNode):
    STOCKS = list(STOCKS)
    GAUGES = [FROM_STOCK, *GAUGES]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompFilmGrain",
            display_name="FilmComp: Film Grain",
            search_aliases=["filmcomp", "grain", "film grain", "add grain", "noise", "film look", "film stock",
                            "8mm", "super 8", "16mm", "super 16", "35mm", "65mm"],
            category=CATEGORY,
            **REPORTING,
            description="Adds film grain to a finished shot that has no film to match (use Film Grain Match when it "
                        "does). New grain every frame, sized for the film gauge and the frame size, colored and "
                        "strongest in the mid-tones like scanned film, and never lifting blacks or dulling whites. "
                        "Put it last: blurring or resizing afterwards smears the grain. The report shows the grain "
                        "added by brightness in Film Grain Match's units, and how much of it is fine enough to be "
                        "lost in encoding.",
            inputs=[
                io.Image.Input("images", tooltip="The finished shot."),
                io.Combo.Input("stock", options=cls.STOCKS, default=cls.STOCKS[0], tooltip=STOCK_TIP),
                io.Combo.Input("gauge", options=cls.GAUGES, default=FROM_STOCK,
                               tooltip="Leave at 'from stock' to use the preset's gauge. Choosing a gauge here "
                                       "overrides the size in the stock name. Smaller film gives bigger, stronger grain."),
                io.Float.Input("strength", default=1.0, min=0.0, max=4.0, step=0.01,
                               tooltip="Overall strength of the grain (1 = the stock's)."),
                io.Float.Input("size", default=1.0, min=0.25, max=4.0, step=0.01,
                               tooltip="Grain size relative to the stock's (strength stays about the same). Below 1 "
                                       "sharpens the grain, for example for a 4K master."),
                io.Float.Input("color", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="How much the grain differs between R, G and B. 0 = colorless grain, 1 = the "
                                       "stock's, 2 = twice as colorful. Color grain survives high-quality masters "
                                       "(ProRes, x264 crf 10) but little of it survives delivery encodes."),
                io.Float.Input("shadows", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Strength toward black, relative to the stock's."),
                io.Float.Input("highlights", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Strength toward white, relative to the stock's."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffff, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the grain. The same seed gives the same grain on the same kind of device."),
                io.Mask.Input("mask", optional=True,
                              tooltip="Where to add grain and how much (0-1; one frame or one per frame). Unconnected: "
                                      "the whole frame."),
            ],
            outputs=[io.Image.Output(display_name="images"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
        )

    @classmethod
    def execute(cls, images, stock, gauge, strength, size, color, shadows, highlights, seed, mask=None) -> io.NodeOutput:
        dev = comfy.model_management.get_torch_device()
        if images.shape[-1] == 1:                          # a gray batch: grain it as RGB
            images = images.expand(-1, -1, -1, 3)
        n, h, w = images.shape[:3]
        g, gname = stock_grain(stock, h, w, dev, gauge, size, color)
        longer = _longer(n, mask=mask)
        if mask is not None:
            # resize the mask's own frames, then repeat a single one (resizing after repeating copies it n times)
            mask = mask[None] if mask.dim() == 2 else mask
            mask = _frames(_mask_resize(mask[:n].float(), h, w), n, "Film Grain", "mask")
        out = add_grain(images, g, seed, strength, shadows, highlights, mask, pbar=comfy.utils.ProgressBar(n))

        mg = None
        if n > 1 and min(h, w) >= MIN_MEASURE:
            mg = _moving_grain(images, out, dev, mask)
        lines = _report(stock, gname, g, strength, mg) + longer
        text = "\n".join(lines)
        return io.NodeOutput(out, text, ui={"text": (text,)})


NODES = [FilmGrain]
