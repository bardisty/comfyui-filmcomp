"""Match Film Look: grade and soften a generated shot to sit next to the film it is cut into.

A generated insert has no film around it to be matched against, so this works on the statistics of a reference shot
from the same film (usually the shot it replaces). Tone: the black point and the highlight ceiling are mapped to the
film's, with a smooth roll-off, while the mid-tones stay where they are (the insert shows different things, so a full
histogram match would move its exposure). Sharpness: the render is blurred until its ratio of fine to coarse detail
matches the film's, measured on bands coarser than the grain so the film's grain doesn't count as detail.
"""

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io, ui

from .ops import REPORTING, _blur

CATEGORY = "FilmComp/Grade"
LUMA = (0.2126, 0.7152, 0.0722)


def _luma(x):
    """[N, H, W, 3] -> [N, H, W]"""
    return LUMA[0] * x[..., 0] + LUMA[1] * x[..., 1] + LUMA[2] * x[..., 2]


def _sample(images, k=12, size=960):
    """A few frames, downsized, on the GPU: [k, h, w, 3]."""
    dev = comfy.model_management.get_torch_device()
    idx = torch.linspace(0, images.shape[0] - 1, min(k, images.shape[0])).round().long()
    x = images[idx, ..., :3].to(dev).float().movedim(-1, 1)
    s = size / max(x.shape[2], x.shape[3])
    if s < 1:
        x = F.interpolate(x, scale_factor=s, mode="area")
    return x.movedim(1, -1)


def _detail_ratio_luma(lum):
    """Mid-band detail relative to coarse detail on [N, 1, H, W] luma, median over frames."""
    b1, b3, b8 = _blur(lum, 1.0), _blur(lum, 3.0), _blur(lum, 8.0)
    r = (b1 - b3).std(dim=(1, 2, 3)) / (b3 - b8).std(dim=(1, 2, 3)).clamp(min=1e-6)
    return float(r.median())


def _detail_ratio(images):
    """Mid-band detail relative to coarse detail, median over frames (bands coarser than film grain)."""
    return _detail_ratio_luma(_luma(images)[:, None])


def _quantiles_1d(x, qs):
    """Exact linear-interpolated quantiles of a 1D tensor via one sort (much faster than torch.quantile on CUDA)."""
    s = torch.sort(x.float()).values
    hi_max = max(s.numel() - 1, 0)
    idx, fracs = [], []
    for q in qs:
        pos = q * hi_max
        lo = min(int(pos), hi_max)
        hi = min(lo + 1, hi_max)
        idx.extend((lo, hi))
        fracs.append(pos - lo)
    vals = s[torch.tensor(idx, device=s.device, dtype=torch.long)].cpu().tolist()
    return [vals[2 * i] + fracs[i] * (vals[2 * i + 1] - vals[2 * i]) for i in range(len(qs))]


def _tone_lut(film_l, rend_l, size=1024):
    """LUT [size] on luma 0-1: render black point -> film's, render highlights -> film's ceiling, mid-tones kept."""
    qs = (0.005, 0.5, 0.995, 0.9995)
    f_lo, _, f_hi, f_top = _quantiles_1d(film_l.flatten()[::7], qs)
    r_lo, r_mid, r_hi, _ = _quantiles_1d(rend_l.flatten()[::7], qs)
    grid = torch.linspace(0, 1, size, device=film_l.device)
    if r_hi - r_lo < 1e-3:
        # A flat render has no usable contrast interval. Do not stretch quantization noise.
        return grid, "insufficient render contrast, tone unchanged"
    # In night shots the median can coincide with black. A forced midtone
    # there turns a single code step into a visible jump. Near either end,
    # fade the midpoint onto the line between the two measured anchors.
    linear_mid = f_lo + (f_hi - f_lo) * (r_mid - r_lo) / (r_hi - r_lo)
    weight = min(1.0, (r_mid - r_lo) / 0.05, (r_hi - r_mid) / 0.05)
    mid = linear_mid + weight * (min(max(r_mid, f_lo), f_hi) - linear_mid)
    xs, ys = [r_lo], [f_lo]
    if r_lo > 0:
        xs.insert(0, 0.0)
        ys.insert(0, max(0.0, f_lo - r_lo))
    if r_lo < r_mid < r_hi:
        xs.append(r_mid)
        ys.append(mid)
    xs.append(r_hi)
    ys.append(f_hi)
    if r_hi < 1:
        xs.append(1.0)
        ys.append(min(1.0, max(f_top, f_hi + 0.01)))
    lut = torch.zeros(size, device=film_l.device)
    for i in range(len(xs) - 1):
        m = (grid >= xs[i]) & (grid <= xs[i + 1])
        t = (grid[m] - xs[i]) / (xs[i + 1] - xs[i])
        lut[m] = ys[i] + t * (ys[i + 1] - ys[i])
    k = torch.exp(-0.5 * (torch.arange(-24, 25, device=lut.device) / 8.0) ** 2)   # smooth the corners (roll-off)
    # Reflect the slope through each endpoint so smoothing cannot lift pure black.
    padded = torch.cat((2 * lut[0] - lut[1:25].flip(0), lut, 2 * lut[-1] - lut[-25:-1].flip(0)))
    lut = F.conv1d(padded[None, None], (k / k.sum())[None, None])[0, 0].clamp(0, 1)
    info = "black %.3f -> %.3f, mid %.3f -> %.3f, highlights %.3f -> %.3f (film ceiling %.3f)" % (
        r_lo, f_lo, r_mid, mid, r_hi, f_hi, f_top)
    return lut, info


def _map_luma(y, lut):
    # Interpolate between entries to avoid banding and preserve sub-code-value detail.
    pos = y * (len(lut) - 1)
    idx = pos.long().clamp(max=len(lut) - 2)
    return torch.lerp(lut[idx], lut[idx + 1], pos - idx)


def _print_tint(film):
    """One midtone chroma offset for the shot. Never copy spatial plate detail."""
    rgb = film.reshape(-1, 3)[::7]
    y = _luma(rgb)
    mid = (y > 0.1) & (y < 0.9)
    chroma = rgb - y[:, None]
    offset = (chroma[mid] if mid.any() else chroma).median(dim=0).values
    return offset - _luma(offset)


COLOR_BANDS = 8            # luma bands the color cast is measured in
CAST_LIMIT = 0.06          # longest cast correction per band, as an RGB offset (about 15 8-bit codes)
SATURATION_RANGE = (0.5, 1.25)
# Saturation is also measured per hue band of each pixel's chroma deviation, centered on these hues. Six bands, one per
# primary and secondary color, keep thousands of pixels in each band of a busy shot.
HUE_NAMES = ("red", "yellow", "green", "cyan", "blue", "magenta")
# A clip shows a hue when that band holds pixels deviating more than HUE_COLORED times the clip's 25th percentile
# deviation, which nearly gray pixels set. On a gray surface that is about 3 standard deviations of the grain's chroma,
# and grain alone puts about 1% of pixels past it, under 0.2% per band. A band where either clip has under HUE_MIN of
# its mid-tone pixels so colored takes the overall gain, and its own gain counts for half at HUE_SHARE.
HUE_COLORED = 4.0
HUE_MIN = 0.005
HUE_SHARE = 0.02


def _band_index(y):
    return (y * COLOR_BANDS).long().clamp(0, COLOR_BANDS - 1)


def _chroma_bands(rgb, y):
    """Median chroma (RGB minus luma) per luma band [bands, 3], and which bands had enough pixels [bands]."""
    idx, c = _band_index(y), rgb - y[:, None]
    med = torch.zeros(COLOR_BANDS, 3, device=rgb.device)
    ok = torch.zeros(COLOR_BANDS, dtype=torch.bool)
    need = max(200, y.numel() // 500)
    for b in range(COLOR_BANDS):
        m = idx == b
        if int(m.sum()) >= need:
            v = c[m].median(dim=0).values
            med[b], ok[b] = v - _luma(v), True   # per-channel medians can carry luma: keep only the color
    return med, ok


def _fill_bands(v, ok):
    """Bands without enough pixels take a value interpolated from their neighbors, and 0 (neutral) past the outermost
    measured band: no cast is guessed for the ends of the tone range the two clips don't both show."""
    good = torch.nonzero(ok).flatten().tolist()
    out = v.clone()
    for b in range(len(v)):
        lo = [g for g in good if g <= b]
        hi = [g for g in good if g >= b]
        if not lo or not hi:
            out[b] = 0.0
        elif lo[-1] != hi[0]:
            out[b] = v[lo[-1]].lerp(v[hi[0]], (b - lo[-1]) / (hi[0] - lo[-1]))
    return out


def _band_curve(v, size=256):
    """[bands, 3] values per band -> a smooth [size, 3] curve over luma 0-1. Each band keeps its own value away from
    its edges (interpolating between band centers would carry a strong band's value into its neighbor)."""
    curve = v[_band_index(torch.linspace(0, 1, size, device=v.device))]
    k = torch.exp(-0.5 * (torch.arange(-24, 25, device=v.device) / 8.0) ** 2)
    padded = F.pad(curve.T[:, None], (24, 24), mode="replicate")
    return F.conv1d(padded, (k / k.sum())[None, None])[:, 0].T


def _spread(rgb, y, med):
    """Median distance of each pixel's chroma from its band's median, mid-tones only (clipped ends carry none), or None
    when too few mid-tone pixels to measure, as in a clip that is all near black or near white."""
    mid = (y > 0.05) & (y < 0.95)
    if int(mid.sum()) < max(200, y.numel() // 500):
        return None
    d = (rgb - y[:, None] - med[_band_index(y)]).norm(dim=1)
    return float(d[mid].median())


def _hue(c):
    """Hue of chroma vectors [..., 3] in band units: 0 red, 1 yellow ... 5 magenta, fractional in between."""
    a = torch.atan2(math.sqrt(0.75) * (c[..., 1] - c[..., 2]), c[..., 0] - 0.5 * (c[..., 1] + c[..., 2]))
    return (a * (len(HUE_NAMES) / (2 * math.pi))) % len(HUE_NAMES)


def _hue_spreads(rgb, y, med):
    """How far mid-tone chroma spreads from its luma band's median, per hue band of that deviation: [(spread or None,
    share of mid-tone pixels colored past HUE_COLORED)]. The spread is the 90th percentile, not _spread's median: most
    pixels in a hue band are nearly gray, with a hue set by grain, and the band's colored surfaces only reach its top."""
    mid = (y > 0.05) & (y < 0.95)
    d = (rgb - y[:, None] - med[_band_index(y)])[mid]
    norm = d.norm(dim=1)
    floor = HUE_COLORED * _quantiles_1d(norm, (0.25,))[0]
    band = (_hue(d) + 0.5).long() % len(HUE_NAMES)
    out = []
    for b in range(len(HUE_NAMES)):
        m = norm[band == b]
        colored = int((m > floor).sum()) / len(d)
        out.append((_quantiles_1d(m, (0.9,))[0] if colored >= HUE_MIN else None, colored))
    return out


def _hue_gains(f, fy, fm, r, ry, rm, full):
    """Saturation gain per hue band, before strength. A band either clip shows too little of takes the overall gain,
    and a thinly shown one leans toward it: the clips needn't show the same things in every hue."""
    gains = []
    for (fs, fn), (rs, rn) in zip(_hue_spreads(f, fy, fm), _hue_spreads(r, ry, rm)):
        if fs is None or rs is None or rs < 1e-4:
            gains.append(full)
            continue
        own = min(max(fs / rs, SATURATION_RANGE[0]), SATURATION_RANGE[1])
        share = min(fn, rn)
        gains.append(full * (own / full) ** (share / (share + HUE_SHARE)))
    return gains


def _color_match(film, rend, strength):
    """Per-tone color cast and saturation to move the render toward the film: (base, cast, gain per hue band) or None,
    and info.

    Both are measured on display-referred RGB, as the tone curve is: chroma is RGB minus luma, so moving it keeps luma.
    """
    f, r = film.reshape(-1, 3)[::7], rend.reshape(-1, 3)[::7]
    fy, ry = _luma(f).clamp(0, 1), _luma(r).clamp(0, 1)
    fm, fok = _chroma_bands(f, fy)
    rm, rok = _chroma_bands(r, ry)
    both = fok & rok
    if not both.any():
        return None, "no tones in common, color unchanged"
    cast = _fill_bands(fm - rm, both)
    norm = cast.norm(dim=1, keepdim=True)
    limited = bool((norm > CAST_LIMIT).any())
    cast = cast * (CAST_LIMIT / norm.clamp(min=CAST_LIMIT)) * strength
    fm, rm = _fill_bands(fm, fok), _fill_bands(rm, rok)
    f_sp, r_sp = _spread(f, fy, fm), _spread(r, ry, rm)
    measured = f_sp is not None and r_sp is not None
    raw = f_sp / r_sp if measured and r_sp > 1e-4 else 1.0
    full = min(max(raw, SATURATION_RANGE[0]), SATURATION_RANGE[1])
    gain = 1 + strength * (full - 1)
    hues = _hue_gains(f, fy, fm, r, ry, rm, full) if measured else [full] * len(HUE_NAMES)
    hues = [1 + strength * (g - 1) for g in hues]
    cast_curve = _band_curve(cast)
    at = [round(t * (len(cast_curve) - 1)) for t in (0.15, 0.5, 0.85)]
    if measured:
        saturation = "saturation x%.2f (film chroma %.1f, render %.1f)%s" % (
            gain, 255 * f_sp, 255 * r_sp, ", limited" if raw != full else "")
        differ = ["%s x%.2f" % (n, g) for n, g in zip(HUE_NAMES, hues) if abs(g - gain) >= 0.05]
        saturation += ("; " + ", ".join(differ)) if differ else ""
    else:
        saturation = "saturation unchanged (too few mid-tones to measure)"
    info = "shadows %+.1f %+.1f %+.1f, mids %+.1f %+.1f %+.1f, highlights %+.1f %+.1f %+.1f (8-bit RGB)%s; %s" % (
        *(255 * cast_curve[at]).flatten().tolist(), ", cast limited" if limited else "", saturation)
    return (_band_curve(rm), cast_curve, torch.tensor(hues, device=cast_curve.device)), info


def _apply_color(x, base, cast, gain, source):
    """Chroma -> base + cast + gain * (chroma - base), per luma, with the gain per hue band of chroma - base, blended
    linearly between neighboring bands' centers so no hue steps. Kept in 0-1 by pulling chroma toward neutral, so
    luma is unchanged. Fades out where `source` (the frame before the tone curve) is near white, so clipped whites,
    which the tone curve may have brought down, stay neutral."""
    y = _luma(x).clamp(0, 1)
    pos = y * (len(base) - 1)
    i = pos.long().clamp(max=len(base) - 2)
    t = (pos - i)[..., None]
    b, o = base[i].lerp(base[i + 1], t), cast[i].lerp(cast[i + 1], t)
    d = x - y[..., None] - b
    h = _hue(d)
    i = h.long().clamp(max=len(gain) - 1)
    g = gain[i].lerp(gain[(i + 1) % len(gain)], h - i)
    c = b + o + g[..., None] * d
    yy = y[..., None]
    room = torch.where(c < 0, yy / (-c).clamp(min=1e-7), (1 - yy) / c.clamp(min=1e-7))
    keep = room.amin(dim=-1, keepdim=True).clamp(max=1)
    fade = ((1 - _luma(source)) / 0.05).clamp(0, 1)[..., None]
    return x.lerp((yy + c * keep).clamp(0, 1), fade)


class MatchFilmLook(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompMatchFilmLook",
            display_name="FilmComp: Match Film Look",
            search_aliases=["filmcomp", "color match", "grade", "black level", "soften", "sharpness match", "film look"],
            category=CATEGORY,
            **REPORTING,
            description="Grades and softens a generated shot to the film it is cut into, using a reference shot from "
                        "the same film (usually the one it replaces). Maps the black point and the highlight ceiling "
                        "to the film's with a smooth roll-off (mid-tones stay). With soften at -1 it also blurs until the "
                        "ratio of fine to coarse detail matches the film's. color_strength above 0 also moves the color cast "
                        "in each tone and the saturation toward the film's. Run it before Film Grain Match.",
            inputs=[
                io.Image.Input("images", tooltip="The generated shot."),
                io.Image.Input("film", tooltip="A reference shot from the film (the shot it replaces)."),
                io.Boolean.Input("tone", default=True,
                                 tooltip="Map the black point and highlights to the film's (no clipped digital whites)."),
                io.Float.Input("tone_strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="How far the tone mapping goes toward the film (1 = all the way)."),
                io.Float.Input("soften", default=0.0, min=-1.0, max=4.0, step=0.05,
                               tooltip="Blur (gaussian sigma, px). 0 = off, for Match Film Optics to soften after this "
                                       "node. -1 = auto: match the film's fine-to-coarse detail ratio. Use it when "
                                       "Match Film Optics doesn't follow."),
                io.Boolean.Input("monochrome_print", default=False, optional=True,
                                 tooltip="For black-and-white scans only. Replace color with a single tint "
                                         "sampled from the reference midtones across the shot."),
                io.Float.Input("color_strength", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="How far the color cast in each tone and the saturation go toward the film's "
                                       "(1 = all the way, limited). 0 = off. Ignored with monochrome_print."),
            ],
            outputs=[io.Image.Output(display_name="images"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
        )

    @classmethod
    def execute(cls, images, film, tone, tone_strength, soften, monochrome_print=False,
                color_strength=0.0) -> io.NodeOutput:
        dev = comfy.model_management.get_torch_device()
        lines = []
        fs, rs = _sample(film), _sample(images)
        tint = _print_tint(fs) if monochrome_print else None
        if tint is not None:
            lines.append("Monochrome print RGB offsets (8-bit): %.2f, %.2f, %.2f" % tuple((255 * tint).tolist()))
        lut = None
        if tone and tone_strength > 0:
            lut, info = _tone_lut(_luma(fs), _luma(rs))
            lines.append("Tone: " + info)
        rs_t = cls._grade(rs, lut, tone_strength) if lut is not None else rs
        color = None
        if color_strength > 0:
            if tint is not None:
                lines.append("Color: unchanged, monochrome_print sets the color")
            else:
                # Measured after the tone curve, so each band compares matched tones.
                color, info = _color_match(fs, rs_t, float(color_strength))
                lines.append("Color: " + info)
        sigma = float(soften)
        if sigma < 0:
            target = _detail_ratio(fs)
            # _blur is linear, so blurring 1-channel luma matches blurring 3-channel RGB identically at 3x less work.
            lum_r = _luma(rs_t)[:, None]
            scale = rs.shape[2] / images.shape[2]
            cache = {}

            def ratio_at(idx):
                v = cache.get(idx)
                if v is None:
                    v = _detail_ratio_luma(lum_r if idx == 0 else _blur(lum_r, (idx / 10.0) * scale))
                    cache[idx] = v
                return v

            r0 = ratio_at(0)
            if r0 <= target:
                # Already softer than target; check 0 and 1 only.
                cand = [0, 1]
            else:
                # Detail ratio decreases smoothly with blur radius: binary search the crossing in 5 steps.
                lo, hi = 0, 30
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if ratio_at(mid) > target:
                        lo = mid
                    else:
                        hi = mid
                cand = [i for i in range(max(0, lo - 1), min(30, hi + 1) + 1)]
            best_idx = min(cand, key=lambda i: (abs(ratio_at(i) - target), i))
            sigma = best_idx / 10.0
            lines.append("Sharpness: film detail ratio %.3f, render %.3f; soften %.2f px (auto)"
                         % (target, r0, sigma))
        else:
            lines.append("Sharpness: soften %.2f px" % sigma)
        out = torch.empty_like(images[..., :3])
        pbar = comfy.utils.ProgressBar(images.shape[0])
        for s in range(0, images.shape[0], 8):
            x = src = images[s:s + 8, ..., :3].to(dev).float()
            if tint is not None:
                y = _luma(x).clamp(0, 1)
                if lut is not None:
                    y = y.lerp(_map_luma(y, lut), tone_strength)
                x = y[..., None] + tint
            elif lut is not None:
                x = cls._grade(x, lut, tone_strength)
            if color is not None:
                x = _apply_color(x, *color, src)
            if sigma > 0:
                x = _blur(x.movedim(-1, 1), sigma).movedim(1, -1)
            out[s:s + 8] = x.clamp(0, 1).to(out.device, out.dtype)
            pbar.update(min(8, images.shape[0] - s))
        text = "\n".join(lines)
        return io.NodeOutput(out, text, ui=ui.PreviewText(text))

    @staticmethod
    def _grade(x, lut, strength):
        y = _luma(x).clamp(0, 1)
        target = _map_luma(y, lut)
        # Lift with neutral light. Scaling RGB by target / y near black can
        # amplify a few blue code values into saturated compression blocks.
        # When darkening, reduce chroma proportionally to stay in gamut.
        gain = (target / y.clamp_min(1e-7)).clamp(max=1.0)
        graded = target[..., None] + (x - y[..., None]) * gain[..., None]
        return x.lerp(graded.clamp(0, 1), strength)


NODES = [MatchFilmLook]
