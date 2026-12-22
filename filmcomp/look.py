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

from .ops import REPORTING, _blur, _read_frames

CATEGORY = "FilmComp/Grade"
LUMA = (0.2126, 0.7152, 0.0722)


def _luma(x):
    """[N, H, W, 3] -> [N, H, W]"""
    return LUMA[0] * x[..., 0] + LUMA[1] * x[..., 1] + LUMA[2] * x[..., 2]


def _sample(images, k=12, size=960):
    """A few frames, downsized, on the GPU: [k, h, w, 3]."""
    dev = comfy.model_management.get_torch_device()
    idx = torch.linspace(0, images.shape[0] - 1, min(k, images.shape[0])).round().long()

    def small(batch):
        x = batch[..., :3].to(dev).float().movedim(-1, 1)
        s = size / max(x.shape[2], x.shape[3])
        if s < 1:
            x = F.interpolate(x, scale_factor=s, mode="area")
        return x.movedim(1, -1)

    if torch.is_tensor(images):
        return small(images[idx, ..., :3])
    return torch.cat([small(_read_frames(images, i)) for i in idx.tolist()])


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


def _tone_points(luma):
    return _quantiles_1d(luma.flatten()[::7], (0.005, 0.5, 0.995, 0.9995))


def _tone_lut(film_l, rend_l, size=1024):
    return _tone_from_points(_tone_points(film_l), rend_l, size)


def _tone_from_points(points, rend_l, size=1024):
    """LUT [size] on luma 0-1: render black point -> film's, render highlights -> film's ceiling, mid-tones kept."""
    f_lo, _, f_hi, f_top = points
    r_lo, r_mid, r_hi, _ = _tone_points(rend_l)
    grid = torch.linspace(0, 1, size, device=rend_l.device)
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
    lut = torch.zeros(size, device=rend_l.device)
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
# The cast is found by moving the render's colors over the film's until the two share the most (_shared_cast). Moves of
# up to CAST_SEARCH 8-bit codes are tried, on colors blurred by CAST_BLUR codes for grain. Each code of distance costs
# CAST_COST of the most any move shares, so of two moves that share about as much, the shorter one wins. A band leans on
# its neighbors (CAST_NEIGHBORS) and on all bands together (CAST_ALL): a cast changes slowly from shadows to highlights,
# and one band alone may hold little that both clips show. When all of that shares less than CAST_SHARED, of the 1 a
# band can share, the clips have no colors in common within reach, as with a heavily tinted film.
CAST_SEARCH = 40
CAST_BLUR = 2.0
CAST_COST = 0.02
CAST_NEIGHBORS = 0.5
CAST_ALL = 1.0
CAST_SHARED = 0.1
COMMON_LEAST = 0.2         # a color is one both clips show from this much of the most common shared color
CHROMA_CELLS = 240         # _chroma_shares counts colors in cells of one 8-bit code, this many to each side of neutral
SATURATION_RANGE = (0.5, 1.25)
# Saturation is also measured per hue band of each pixel's chroma deviation, centered on these hues. Six bands, one per
# primary and secondary color, keep thousands of pixels in each band of a busy shot.
HUE_NAMES = ("red", "yellow", "green", "cyan", "blue", "magenta")
# A clip shows a hue when that band holds pixels deviating more than HUE_COLORED times the chroma noise (_chroma_noise):
# about 3 standard deviations of the grain's chroma, which grain alone passes on about 1% of gray pixels, under 0.2% per
# band. The floor is at least HUE_FLOOR (3 8-bit codes), so codec noise doesn't count as color in a clip with many
# exactly neutral pixels. A band where either clip has under HUE_MIN of its mid-tone pixels so colored takes the overall
# gain, and its own gain counts for half at HUE_SHARE.
HUE_COLORED = 4.0
HUE_FLOOR = 3 / 255
# A band's own gain compares the film's colored pixels with the render's at these levels of each (the 50th to 90th
# percentile), and is chosen from HUE_GRID gains across HUE_SEARCH (see _hue_gains), wider than SATURATION_RANGE so a
# hue whose right gain lies past the limits finds it there, and is then limited as the overall gain is
HUE_LEVELS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
HUE_SEARCH = (0.25, 2.5)
HUE_GRID = 91
HUE_MIN = 0.005
HUE_SHARE = 0.02
HUE_TIE = 0.015            # gains whose level ratios sit this close to the best fit's (mean log difference) fit as well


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


def _chroma_axes():
    """[2, 3]: two perpendicular directions in RGB that carry no luma. They span all chroma vectors."""
    n = torch.tensor(LUMA) / torch.tensor(LUMA).norm()
    u = torch.tensor([1.0, 0.0, -1.0])
    u = u - (u @ n) * n
    u = u / u.norm()
    return torch.stack((u, torch.linalg.cross(n, u)))


def _chroma_shares(rgb, y):
    """The colors of each luma band's mid-tones: [bands, cells, cells], the share of the band's pixels in each cell of
    chroma along _chroma_axes, and [bands], each band's share of all mid-tone pixels. On the CPU, so that every device
    finds the same cast."""
    mid = (y > 0.05) & (y < 0.95)
    size = 2 * CHROMA_CELLS + 1
    at = ((rgb - y[:, None])[mid] @ _chroma_axes().T.to(rgb)).cpu() * 255
    at = at.clamp(-CHROMA_CELLS, CHROMA_CELLS - 0.001) + CHROMA_CELLS
    cell = at.floor()
    part, cell = at - cell, cell.long()
    band = _band_index(y[mid]).cpu()
    counts = torch.zeros(COLOR_BANDS * size * size)
    for i in (0, 1):      # a pixel counts toward the four cells around it, by how close it is to each
        for j in (0, 1):
            weight = (part[:, 0] if i else 1 - part[:, 0]) * (part[:, 1] if j else 1 - part[:, 1])
            counts.index_add_(0, (band * size + cell[:, 0] + i) * size + cell[:, 1] + j, weight)
    counts = counts.view(COLOR_BANDS, size, size)
    total = counts.sum((1, 2))
    return counts / total.clamp(min=1)[:, None, None], total / total.sum().clamp(min=1)


def _shared_cast(film, render, both, f_median, r_median):
    """How far the film's colors sit from the render's in each luma band of `both` [bands], from their _chroma_shares:
    the film's and the render's color of one thing that both show, each [bands, 3], whose difference is the cast. That
    thing is what the film's median sits on, if the render shows it. Without colors in common within reach, they are the
    two medians.

    A difference of medians is a cast only when both medians sit on the same thing. With red over a third of the film
    and two thirds of the render, one sits on the gray and the other on the red. What two clips share doesn't depend on
    how much of the frame a color covers: with no cast, the gray and the red both coincide where they are, and any move
    loses one of them."""
    step, keep = 2, 2 * CAST_SEARCH      # every second cell is enough after the blur, and far colors decide nothing
    r = math.ceil(3 * CAST_BLUR)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1.0) / CAST_BLUR) ** 2)
    k = k / k.sum()

    def near(shares):
        a, b = CHROMA_CELLS - keep - r, CHROMA_CELLS + keep + r + 1
        v = shares[:, None, a:b, a:b]
        return step * step * F.conv2d(F.conv2d(v, k[None, None, :, None]), k[None, None, None])[:, 0, ::step, ::step]

    (f, f_tones), (r_, r_tones) = film, render
    n = CAST_SEARCH // step
    f, moved = near(f), F.pad(near(r_), (n, n, n, n))
    size = f.shape[-1]
    # own[band, i, j]: what the two clips share after the render's colors move by i - n and j - n steps
    own = torch.stack([torch.minimum(f[:, :, None], moved[:, 2 * n - i:2 * n - i + size].unfold(2, size, 1).flip(2))
                       .sum((1, 3)) for i in range(2 * n + 1)], 1) * both[:, None, None]
    tones = torch.minimum(f_tones, r_tones) * both
    shared = own + CAST_ALL * (own * tones[:, None, None]).sum(0) / tones.sum().clamp(min=1e-6)
    shared[1:] += CAST_NEIGHBORS * own[:-1]
    shared[:-1] += CAST_NEIGHBORS * own[1:]
    moves = step * torch.arange(-n, n + 1.0)
    cost = CAST_COST * (moves[:, None] ** 2 + moves ** 2).sqrt()

    def peak(v, i):
        """How far the peak at i sits from it, in steps, from a parabola through it and its neighbors."""
        if i in (0, len(v) - 1):
            return 0.0
        a, b, c = v[i - 1:i + 2].tolist()
        bend = a - 2 * b + c
        return min(max(0.5 * (a - c) / bend, -1.0), 1.0) if bend < 0 else 0.0

    axes = _chroma_axes()
    f_color, r_color = 255 * f_median.cpu() @ axes.T, 255 * r_median.cpu() @ axes.T
    cells = step * torch.arange(size) - keep
    for b in torch.nonzero(both).flatten().tolist():
        most = float(shared[b].max())
        if most < CAST_SHARED:
            continue
        i, j = divmod(int((shared[b] / most - cost).argmax()), len(moves))
        cast = torch.stack((moves[i], moves[j])) + step * torch.tensor([peak(shared[b, :, j], i), peak(shared[b, i], j)])
        here, there = f[b], moved[b, 2 * n - i:2 * n - i + size, 2 * n - j:2 * n - j + size]
        together = torch.minimum(here, there)
        common = (together >= COMMON_LEAST * together.max()) & (together > 0)
        away = (cells[:, None] - f_color[b, 0]) ** 2 + (cells - f_color[b, 1]) ** 2
        if not common.flatten()[away.argmin()]:
            # The render shows little of what the film's median sits on. Take the nearest color that is a cluster of the
            # film's own and is in the render too, not one where the edges of two different colors overlap.
            common &= (here == F.max_pool2d(here[None], 5, 1, 2)[0]) & (there >= 0.5 * here)
            if not common.any():
                f_color[b] = r_color[b] + cast
                continue
            i, j = divmod(int(away.masked_fill(~common, math.inf).argmin()), size)
            f_color[b] = step * torch.tensor([i + peak(here[:, j], i), j + peak(here[i], j)]) - keep
        r_color[b] = f_color[b] - cast
    return f_color @ axes / 255, r_color @ axes / 255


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


def _chroma_noise(x):
    """The chroma noise of a clip [N, H, W, 3]: the 25th percentile length of the chroma difference between mid-tone
    pixels 4 apart, over sqrt 2 (on gray grain, 0.76 standard deviations). A difference cancels a surface's own color and
    its luma band's median, so a colorful clip or one whose median sits off neutral measures its grain, not its colors;
    4 pixels apart clears 4:2:0 chroma and fine grain."""
    if x.shape[1] < 5 or x.shape[2] < 5:
        return 0.0
    c, y = x - _luma(x)[..., None], _luma(x)
    diffs = []
    for a, b, ya in ((c[:, :, 4:], c[:, :, :-4], y[:, :, :-4]), (c[:, 4:], c[:, :-4], y[:, :-4])):
        mid = (ya > 0.05) & (ya < 0.95)
        diffs.append((a - b)[mid][::7])
    n = torch.cat(diffs).norm(dim=1) / math.sqrt(2)
    return _quantiles_1d(n, (0.25,))[0] if n.numel() else 0.0


def _hue_floor(x):
    """The deviation past which a pixel counts as colored in clip x [N, H, W, 3]."""
    return max(HUE_COLORED * _chroma_noise(x), HUE_FLOOR)


def _hue_bands(rgb, y, med):
    """Mid-tone chroma deviations from their luma band's median, per hue band of the deviation: [the band's deviation
    lengths, largest first], and the number of mid-tone pixels."""
    mid = (y > 0.05) & (y < 0.95)
    d = (rgb - y[:, None] - med[_band_index(y)])[mid]
    norm = d.norm(dim=1)
    band = (_hue(d) + 0.5).long() % len(HUE_NAMES)
    return [norm[band == b].sort(descending=True).values for b in range(len(HUE_NAMES))], len(d)


def _hue_levels(v, count):
    """The HUE_LEVELS percentiles of a band's colored pixels, from its deviations, largest first, of which the first
    `count` are colored."""
    levels = torch.tensor(HUE_LEVELS, device=v.device)
    return v[:count][((1 - levels) * (count - 1)).round().long()]


def _hue_gains(reference, render, full, floors):
    """Saturation gain per hue band, before strength; whether the gain applied sits at the end of SATURATION_RANGE; and
    the share of the clips' mid-tone pixels the band was measured on (0 when it takes the overall gain). `reference`
    and `render` are the two clips' _hue_bands and `floors` their _hue_floor.

    A band's own gain k is the one its colored pixels agree on: at each HUE_LEVELS percentile, the film's pixel over
    the render's should read k. Percentiles of the colored pixels don't depend on how much of the frame the hue covers,
    and a hue k times as saturated is k times as far out at every level. For each gain tried (HUE_GRID across
    SATURATION_RANGE), the two clips are cut at floors that match it, the render's at least its own and the film's
    divided by the gain, the film's that times the gain, so a grainy film and a clean render compare the same range of
    colors, and a clip k times as saturated, grain and all, compares the same pixels. The gain whose level ratios sit
    closest to it, leaving out the two furthest levels (an object of that hue only one clip shows, or a faint wash
    under the subject), wins; near-ties go to the one nearest the overall gain. A band either clip shows too little of
    takes the overall gain, and a thinly shown one leans toward it: the clips needn't show the same things in every
    hue."""
    gains, limited, shares = [], [], []
    for tried in _try_gains(reference, render, floors):
        if not tried:
            gains.append(full)
            limited.append(False)
            shares.append(0.0)
            continue
        best = min(v[0] for v in tried)
        _, raw, share, _, _ = min((v for v in tried if v[0] <= best + HUE_TIE), key=lambda v: abs(v[1] - full))
        own = min(max(raw, SATURATION_RANGE[0]), SATURATION_RANGE[1])
        gains.append(full * (own / full) ** (share / (share + HUE_SHARE)))
        limited.append(own != raw and abs(gains[-1] - own) < 0.005)   # the gain applied is at the range's end
        shares.append(share)
    return gains, limited, shares


def _try_gains(reference, render, floors):
    """Per hue band, the gains of HUE_GRID at which both clips show enough of the hue (see _hue_gains), each as: how far
    its level ratios sit from it, the gain, the band's share, and the film's and the render's middle level."""
    (f_bands, f_n), (r_bands, r_n) = reference, render
    f_floor, r_floor = floors
    grid = torch.linspace(HUE_SEARCH[0], HUE_SEARCH[1], HUE_GRID).tolist()
    keep, middle = len(HUE_LEVELS) - 2, len(HUE_LEVELS) // 2
    bands = []
    for fv, rv in zip(f_bands, r_bands):
        tried = []
        for k in grid:
            cut = max(r_floor, f_floor / k)
            f_count, r_count = int((fv > k * cut).sum()), int((rv > cut).sum())
            share = min(f_count / f_n, r_count / r_n)
            if share < HUE_MIN:
                continue
            f_levels, r_levels = _hue_levels(fv, f_count), _hue_levels(rv, r_count).clamp(min=1e-6)
            ratios = (f_levels / r_levels).clamp(min=1e-6)
            miss = float((ratios.log() - math.log(k)).abs().sort().values[:keep].mean())
            tried.append((miss, k, share, f_levels[middle], r_levels[middle]))
        bands.append(tried)
    return bands


def _overall_gain(reference, render, floors):
    """The film's overall saturation over the render's, with the film's and the render's typical colored deviation, or
    None when no hue band shows enough color in both clips.

    The ratio of the two clips' _spread follows how much of the frame is colored: with a third of it red, the median
    pixel is gray and the ratio compares the grain. This averages the gains the hue bands fit on their own (as log
    gains), each weighted by its share and by how closely its levels agree on the gain. A hue the clips show on
    different things (a red car in one, a faint warm wash in the other) agrees on none, and would swing a plain average.
    Pooling the hues into one fit would read a different mix of hues as a different saturation."""
    best = [min(tried, key=lambda v: v[0]) for tried in _try_gains(reference, render, floors) if tried]
    if not best:
        return None
    weights = [share / (miss + HUE_TIE) ** 2 for miss, _, share, _, _ in best]

    def mean(values):
        return math.exp(sum(w * math.log(max(float(v), 1e-6)) for w, v in zip(weights, values)) / sum(weights))

    _, gains, _, f_levels, r_levels = zip(*best)
    return mean(gains), mean(f_levels), mean(r_levels)


def _color_match(film, rend, strength):
    """Per-tone color cast and saturation to move the render toward the film: (base, cast, gain per hue band) or None,
    and info.

    Both are measured on display-referred RGB, as the tone curve is: chroma is RGB minus luma, so moving it keeps luma.
    """
    f = film.reshape(-1, 3)[::7]
    fy = _luma(f).clamp(0, 1)
    fm, fok = _chroma_bands(f, fy)
    return _match_palette(fm, fok, _spread(f, fy, _fill_bands(fm, fok)), _hue_floor(film), _chroma_shares(f, fy),
                          lambda base: _hue_bands(f, fy, base), rend, strength)


def _match_palette(fm, fok, f_sp, f_floor, f_shares, f_hues, rend, strength):
    """Fit the render to the reference's cast and saturation after the tone pass. The reference comes as its
    _chroma_bands, _spread, _hue_floor and _chroma_shares, and a function that gives its _hue_bands around a base color
    per band. A version 1 profile has no _chroma_shares: its cast is the difference of the two clips' medians."""
    r = rend.reshape(-1, 3)[::7]
    ry = _luma(r).clamp(0, 1)
    rm, rok = _chroma_bands(r, ry)
    both = fok & rok
    if not both.any():
        return None, "no tones in common, color unchanged"
    # Saturation is measured from a base color per band, which has to be the same thing in both clips
    f_base, r_base = fm, rm
    if f_shares is not None:
        f_base, r_base = (v.to(fm) for v in _shared_cast(f_shares, _chroma_shares(r, ry), both, fm, rm))
    cast = _fill_bands(f_base - r_base, both)
    norm = cast.norm(dim=1, keepdim=True)
    limited = bool((norm > CAST_LIMIT).any())
    cast = cast * (CAST_LIMIT / norm.clamp(min=CAST_LIMIT)) * strength
    r_sp = _spread(r, ry, _fill_bands(rm, rok))
    base = _fill_bands(r_base, rok)
    measured = f_sp is not None and r_sp is not None
    raw = f_sp / r_sp if measured and r_sp > 1e-4 else 1.0
    if measured:
        floors = f_floor, _hue_floor(rend)
        f_bands, r_bands = f_hues(_fill_bands(f_base, fok)), _hue_bands(r, ry, base)
    fitted = _overall_gain(f_bands, r_bands, floors) if measured else None
    if fitted is not None:   # otherwise the clips show too little color for a fit, and the spreads are all there is
        raw, f_sp, r_sp = fitted
    full = min(max(raw, SATURATION_RANGE[0]), SATURATION_RANGE[1])
    gain = 1 + strength * (full - 1)
    hues, hue_limited, hue_shares = (_hue_gains(f_bands, r_bands, full, floors) if measured else
                                     ([full] * len(HUE_NAMES), [False] * len(HUE_NAMES), [0.0] * len(HUE_NAMES)))
    hues = [1 + strength * (g - 1) for g in hues]
    cast_curve = _band_curve(cast)
    at = [round(t * (len(cast_curve) - 1)) for t in (0.15, 0.5, 0.85)]
    if measured:
        saturation = "saturation x%.2f (film chroma %.1f, render %.1f)%s" % (
            gain, 255 * f_sp, 255 * r_sp, ", limited" if raw != full else "")
        differ = ["%s x%.2f%s" % (n, g, " (limited)" if lim else "")
                  for n, g, lim in zip(HUE_NAMES, hues, hue_limited) if abs(g - gain) >= 0.05]
        saturation += ("; by hue: " + ", ".join(differ)) if differ else ""
    else:
        saturation = "saturation unchanged (too few mid-tones to measure)"
    info = "shadows %+.1f %+.1f %+.1f, mids %+.1f %+.1f %+.1f, highlights %+.1f %+.1f %+.1f (8-bit RGB)%s; %s" % (
        *(255 * cast_curve[at]).flatten().tolist(), ", cast limited" if limited else "", saturation)
    return (_band_curve(base), cast_curve, torch.tensor(hues, device=cast_curve.device),
            torch.tensor(hue_shares, device=cast_curve.device)), info


def _apply_color(x, base, cast, gain, shares, source):
    """Chroma -> base + cast + gain * (chroma - base), per luma, with the gain per hue band of chroma - base, blended
    linearly between neighboring bands' centers, so no hue steps. Next to a thin band, measured on under HUE_SHARE of
    the pixels and under a quarter as many as it (`shares`; an unmeasured band, at 0, takes the overall gain), a band
    keeps its own gain to the edge of its band, where its pixels were measured, and the blend happens over the thin
    band's half. Kept in 0-1 by pulling chroma toward neutral, so luma is unchanged. Fades out where `source` (the
    frame before the tone curve) is near white, so clipped whites, which the tone curve may have brought down, stay
    neutral."""
    y = _luma(x).clamp(0, 1)
    pos = y * (len(base) - 1)
    i = pos.long().clamp(max=len(base) - 2)
    t = (pos - i)[..., None]
    b, o = base[i].lerp(base[i + 1], t), cast[i].lerp(cast[i + 1], t)
    d = x - y[..., None] - b
    h = _hue(d)
    i = h.long().clamp(max=len(gain) - 1)
    j = (i + 1) % len(gain)
    t = h - i
    weak_i = (shares[i] < 0.25 * shares[j]) & (shares[i] < HUE_SHARE)
    weak_j = (shares[j] < 0.25 * shares[i]) & (shares[j] < HUE_SHARE)
    t = torch.where(weak_j, (2 * t - 1).clamp(0, 1), torch.where(weak_i, (2 * t).clamp(0, 1), t))
    g = gain[i].lerp(gain[j], t)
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
                               tooltip="How far the color cast in each tone and the saturation in each hue go toward "
                                       "the film's (1 = all the way, limited). 0 = off. Ignored with monochrome_print."),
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
