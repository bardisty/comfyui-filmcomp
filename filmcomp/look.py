"""Match Film Look: grade and soften a generated shot to sit next to the film it is cut into.

A generated insert has no film around it to be matched against, so this works on the statistics of a reference shot
from the same film (usually the shot it replaces). Tone: the black point and the highlight ceiling are mapped to the
film's, with a smooth roll-off, while the mid-tones stay where they are (the insert shows different things, so a full
histogram match would move its exposure). Sharpness: the render is blurred until its ratio of fine to coarse detail
matches the film's, measured on bands coarser than the grain so the film's grain doesn't count as detail.
"""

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
                        "ratio of fine to coarse detail matches the film's. Run it before Film Grain Match.",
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
            ],
            outputs=[io.Image.Output(display_name="images"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
        )

    @classmethod
    def execute(cls, images, film, tone, tone_strength, soften, monochrome_print=False) -> io.NodeOutput:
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
        sigma = float(soften)
        if sigma < 0:
            target = _detail_ratio(fs)
            rs_t = rs
            if lut is not None:
                rs_t = cls._grade(rs, lut, tone_strength)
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
            x = images[s:s + 8, ..., :3].to(dev).float()
            if tint is not None:
                y = _luma(x).clamp(0, 1)
                if lut is not None:
                    y = y.lerp(_map_luma(y, lut), tone_strength)
                x = y[..., None] + tint
            elif lut is not None:
                x = cls._grade(x, lut, tone_strength)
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
