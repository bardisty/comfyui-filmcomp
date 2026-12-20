"""Measure reusable grain statistics in three brightness ranges. No source pixels survive analysis."""
import math

import torch

import comfy.model_management
import comfy.utils

from .grain import BANDS, CLIP_HI, CLIP_LO, MAD, _Filters, _GrainBasis, _resample, _sinc_taps
from .ops import _max_square, _read_frames

# Store a few scales so a smaller render doesn't inherit high frequencies lost on downsampling.
MAX_EDGE = 2048
TONES = ("shadows", "midtones", "highlights")
# Treat a pair as a repeat only when it shows less than a quarter of the change
# seen elsewhere. Quiet footage can have very little change in every pair.
REPEAT_RATIO = 0.25


def _size(images, edge):
    h, w = images.shape[1:3]
    return round(h * edge / max(h, w)), round(w * edge / max(h, w))


def _pair_change(first, second):
    # A repeat can still have compression noise. Cap differences at one 8-bit level
    # so a few changed blocks can't make the whole frame look different.
    step = max(1, max(first.shape[:2]) // 128)
    a, b = (image[::step, ::step, :3].float() for image in (first, second))
    return (a - b).abs().mul_(255).clamp_max_(1).mean().item()


def _moving_pair(images, i, reserved):
    a, b = _read_frames(images, i, 2)
    change = _pair_change(a, b)
    # Regular spacing can land every sample on a repeated frame. Try one adjacent
    # pair without counting the same transition twice or scanning a long hold.
    neighbor = i + 1 if i + 2 < len(images) else i - 1
    if change < REPEAT_RATIO and neighbor >= 0 and neighbor not in reserved:
        reserved.add(neighbor)
        # Reuse the common frame so a file-backed sample can keep reading forward.
        if neighbor > i:
            alternative = b, _read_frames(images, i + 2)[0]
        else:
            alternative = _read_frames(images, i - 1)[0], a
        other = _pair_change(*alternative)
        if change < REPEAT_RATIO * other:
            return alternative, other
    return (a, b), change


def _measure(images, edge, moving, filters):
    """Pooled robust RGB deviations per tone and size, in 8-bit levels. Sample adjacent pairs across the shot."""
    size = _size(images, edge)
    if min(size) < 16:
        return None
    n = len(images) - int(moving)
    if n <= 0:
        return None
    indices = torch.linspace(0, n - 1, min(n, 8)).round().long().tolist()
    reserved = set(indices)
    samples = [[] for _ in TONES]
    # Use Film Grain Match's resampler with the three Lanczos lobes used by Working
    # Resolution. Area pooling blurs fine grain even for a tiny reduction in size.
    down = [None if src == dst else tuple(t.to(filters.dev) for t in _sinc_taps(src, dst, a=3))
            for src, dst in zip(images.shape[1:3], size)]

    def frame(image):
        x = image[..., :3].to(filters.dev).float().movedim(-1, 0)
        return _resample(x, down) * 255

    peak = 0.
    for i in indices:
        comfy.model_management.throw_exception_if_processing_interrupted()
        pair, change = _moving_pair(images, i, reserved) if moving else (_read_frames(images, i), 0.)
        peak = max(peak, change)
        x = frame(pair[0])
        scene = residual = x
        if moving:
            other = frame(pair[1])
            scene = (x + other) / 2
            residual = (x - other) / math.sqrt(2)
            motion = filters.blur(residual.abs().mean(0, keepdim=True), 2)[0]
        lum = filters.blur(scene.mean(0, keepdim=True), 2)
        gradient = _max_square(filters.gradient(lum)[None, None], 3)[0, 0]
        lum = lum[0]
        eligible = (lum > CLIP_LO) & (lum < CLIP_HI) & (gradient < 12)
        bands = torch.cat(filters.bands(residual)).flatten(1)
        for j, mask in enumerate((lum < 85, (lum >= 85) & (lum < 170), lum >= 170)):
            # A global gradient cutoff can reject every sample in the grainiest tone.
            select = eligible & mask
            g = gradient[select][::7]
            if not g.numel():
                continue
            select &= gradient <= g.kthvalue(max(1, round(g.numel() * 0.35))).values
            if moving:
                select &= motion <= 3 * motion[select][::7].median().clamp_min(0.01)
            pixels = torch.where(select.flatten())[0]
            if pixels.numel():
                # Retain at most 4096 spatial samples per tone per frame, even for large scans.
                values = bands.index_select(1, pixels[::math.ceil(pixels.numel() / 4096)])
                samples[j].append((change, values))
    levels, medium = [], []
    for tone in samples:
        # Drop remaining repeats relative to the shot. A completely frozen shot
        # must still measure zero so Check Shot can distinguish it from missing data.
        parts = [values for change, values in tone if change >= REPEAT_RATIO * peak]
        if sum(p.shape[1] for p in parts) < 64:
            levels.append(None)
            continue
        values = torch.cat(parts, 1)
        values -= values.median(1, keepdim=True).values
        sigma = MAD * values.abs().median(1).values
        levels.append(sigma.reshape(3, 3).tolist())
        bound = 4 * sigma[3:6, None]
        medium.append(values[3:6].clamp(-bound, bound))
    if not medium:
        return None
    # RGB correlation is measured on the middle size band, with outliers clipped.
    v = torch.cat(medium, 1).cpu().double()
    cov = v @ v.T
    std = cov.diag().clamp_min(1e-12).sqrt()
    corr = (cov / torch.outer(std, std)).clamp(-1, 1)
    corr.fill_diagonal_(1)
    return {"edge": edge, "levels": levels, "correlation": corr.tolist()}


def measure_scales(film, moving, render_edge=0):
    h, w = film.shape[1:3]
    edge = min(MAX_EDGE, max(h, w))
    edges = [edge]
    # Even a slight reduction filters out some fine grain. Measure just below
    # native size (about one pixel off the short edge) so interpolation between
    # filtered sizes doesn't pull unfiltered grain into a smaller render.
    if edge == max(h, w) and min(h, w) >= 32:
        edges.append(edge - round(edge / min(h, w)))
    while min(_size(film, edge // 2)) >= 32:
        edge //= 2
        edges.append(edge)
        if edge <= 320:
            break
    filters = _Filters(torch.device(comfy.model_management.get_torch_device()))
    scales = []
    for edge in edges:
        stats = _measure(film, edge, moving, filters)
        if stats is not None and _levels(stats, "cpu").max() > 1e-4:
            scales.append(stats)
            # The finishing nodes only need the scales bracketing this render.
            if edge <= render_edge:
                break
    return scales


def _levels(stats, dev):
    """Interpolate an absent midtone. Extend the nearest measured amount into an unmeasured end."""
    if stats is None:
        return torch.zeros(3, 3, 3, device=dev)
    low, mid, high = stats["levels"]
    if mid is None:
        if low is not None and high is not None:
            mid = torch.tensor([low, high]).mean(0).tolist()
        else:
            mid = low or high
    return torch.tensor([low or mid, mid, high or mid], device=dev, dtype=torch.float32)


def _target(scales, edge, dev):
    large = next((s for s in reversed(scales) if s["edge"] >= edge), scales[0])
    small = next((s for s in scales if s["edge"] <= edge), scales[-1])
    a = _levels(large, dev)
    if large is small:
        return a, large["correlation"]
    weight = (large["edge"] - edge) / (large["edge"] - small["edge"])
    return a.lerp(_levels(small, dev), weight), (large if weight < 0.5 else small)["correlation"]


def fit_missing(images, scales, moving, strength, seed):
    """Fit once per shot. Each call to the returned function advances the same grain sequence."""
    dev = torch.device(comfy.model_management.get_torch_device())
    filters = _Filters(dev)
    h, w = images.shape[1:3]
    edge = min(max(h, w), scales[0]["edge"])
    size = _size(images, edge)
    if min(size) < 16:
        return None, "WARNING: Grain skipped. The working area is too small."
    target, corr = _target(scales, edge, dev)
    moving = moving and len(images) > 1
    measured = _measure(images, edge, moving, filters)
    want = (target.square() - _levels(measured, dev).square()).clamp_min(0)
    if want.max().item() < 1e-6:
        return None, "Grain unchanged. No measurable deficit."
    basis = _GrainBasis(filters, torch.tensor(corr, dtype=torch.float32, device=dev))
    # [tone, channel, size]. Blend amplitudes continuously over brightness.
    amps = torch.stack([basis._solve_nnls(row) for row in want]).sqrt()
    up = None
    if size != (h, w):
        up = [tuple(t.to(dev) for t in _sinc_taps(a, b)) for a, b in zip(size, (h, w))]
    gen = torch.Generator(device=dev).manual_seed(seed)

    def apply(image):
        comfy.model_management.throw_exception_if_processing_interrupted()
        src = image[..., :3].to(dev).float().movedim(-1, 0)
        lum = filters.blur(src.mean(0, keepdim=True), 3)
        t = (lum * 3 - 0.5).clamp(0, 2)
        noise = torch.zeros_like(src)
        # The fit adds variances. Independent draws keep overlapping bands from reinforcing each other.
        for j, limits in enumerate(BANDS):
            band = filters.band(basis.white(*size, gen), *limits)
            grain = band / basis.unit[j][:, None, None]
            if up is not None:
                grain = _resample(grain, up)
            a, b, c = amps[:, :, j, None, None].unbind()
            gain = a.lerp(b, t.clamp_max(1)).lerp(c, (t - 1).clamp_min(0))
            noise.addcmul_(grain, gain)
        noise *= strength / 255
        # Keep three standard deviations of headroom at the black and white points.
        room = torch.minimum(src, 1 - src).clamp_min(0)
        noise *= (room / (3 * noise.std((1, 2), keepdim=True).clamp_min(1e-7))).clamp_max(1)
        image[..., :3] = (src + noise).clamp(0, 1).movedim(0, -1).to(image)

    method = "moving" if moving else "per frame"
    note = " No reliable render grain measurement. Used the full target." if measured is None else ""
    return apply, f"Grain ({method}, {edge} px long edge) at {strength:.0%}, seed {seed}." + note


def add_missing(images, scales, moving, strength, seed):
    apply, report = fit_missing(images, scales, moving, strength, seed)
    if apply is not None:
        progress = comfy.utils.ProgressBar(len(images))
        for image in images:
            apply(image)
            progress.update(1)
    return report
