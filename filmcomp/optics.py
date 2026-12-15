"""Shot-level optics matching from isolated edge profiles, before adding film grain."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

import comfy.utils
from comfy_api.latest import io
from .ops import REPORTING, _frames, _mask_resize

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
_DISTANCE = np.arange(-12, 13, dtype=np.float32)


@dataclass(frozen=True)
class _Optics:
    # Displacements at the corner, relative to green. Positive is outward.
    red: float = 0.0
    blue: float = 0.0
    chroma: float = 0.0
    bloom: float = 0.0
    halation: float = 0.0
    softness: float = 0.0


def _linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _profiles(rgb, region=None, *, origin=(0, 0), frame_shape=None, limit=3000):
    """Sample from dark to light, perpendicular to locally strongest luma edges."""
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        return None
    y = cv2.GaussianBlur(rgb @ _LUMA, (0, 0), 0.85)
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=0.125)
    mag = cv2.magnitude(dx, dy)
    # Select edge centers before subsampling. Keep the real pixels on either side
    # of each edge and the original lens center, even for an off-axis region.
    candidates = mag[13:-13, 13:-13] > 0.029
    if region is not None:
        candidates &= region[13:-13, 13:-13] > 0.5
    yy, xx = np.nonzero(candidates)
    if not len(xx):
        return None
    # Bound analysis cost on detailed frames. Keep samples from across the field.
    step = max(1, math.ceil(len(xx) / 18000))
    x, y = xx[::step].astype("f") + 13, yy[::step].astype("f") + 13
    p = (y.astype(int), x.astype(int))
    nx, ny = dx[p] / mag[p], dy[p] / mag[p]
    peak = (mag[p] >= cv2.remap(mag, x - nx, y - ny, cv2.INTER_LINEAR).ravel()) & (
        mag[p] > cv2.remap(mag, x + nx, y + ny, cv2.INTER_LINEAR).ravel()
    )
    ids = np.flatnonzero(peak)
    if not len(ids):
        return None
    if len(ids) > limit:
        ids = ids[np.linspace(0, len(ids) - 1, limit).astype(int)]
    x, y, nx, ny = (v[ids] for v in (x, y, nx, ny))
    samples = cv2.remap(
        rgb, x[:, None] + nx[:, None] * _DISTANCE, y[:, None] + ny[:, None] * _DISTANCE, cv2.INTER_LINEAR
    )
    # Projection of a unit radial scale change onto the edge normal.
    if frame_shape is not None:
        h, w = frame_shape
        x, y = x + origin[0], y + origin[1]
    r = ((2 * x - w + 1) * nx + (2 * y - h + 1) * ny) / math.hypot(w - 1, h - 1)
    return samples, r, nx, ny


def _radial(displacement, r, nx, ny):
    """Separate a radial fringe from uniform channel misregistration and reject inconsistent edges."""
    use = (np.abs(r) > 0.20) & (np.abs(displacement) < 4)
    if use.sum() < 32:
        return None
    a = np.stack((r, nx, ny), axis=1)[use]
    b = displacement[use]
    for _ in range(3):
        if len(a) < 24 or np.linalg.cond(a) > 8:
            return None
        fit = np.linalg.lstsq(a, b, rcond=None)[0]
        residual = abs(b - a @ fit)
        scatter = float(np.median(residual))
        good = residual <= max(0.075, 3 * scatter)
        a, b = a[good], b[good]
    if scatter > 0.20 or len(a) < use.sum() * 0.55:
        return None
    return float(fit[0]) if abs(fit[0]) > max(0.075, 1.5 * scatter) else 0.0


def _width2(step):
    # Variance of a line spread function. Clip negative lobes from grain or ringing.
    g = np.maximum(np.diff(step[:, 5:20], axis=1), 0)
    g /= np.maximum(g.sum(1, keepdims=True), 1e-6)
    t = _DISTANCE[5:19]
    return g @ (t * t) - (g @ t) ** 2


def _edge_variance(l):
    """Estimate core blur from local contrast divided by peak slope, including thin bright lines."""
    # A Gaussian step's peak slope is contrast / (sqrt(2*pi) * sigma).
    # A tube can fall back to black immediately after the rise. Ignore this fall,
    # but reject additional rises, which usually mean texture or crossing edges.
    g = np.diff(l[:, 8:17], axis=1)
    rise = l[:, 12:17].max(1) - l[:, 8:13].min(1)
    peak = g[:, 2:6].max(1)
    valid = (rise > 0.30) & (np.maximum(g, 0).sum(1) < 1.15 * rise) & (peak >= g.max(1)) & (peak > 0.02)
    if valid.sum() < 48:
        return None
    sigma = np.median(rise[valid] / peak[valid]) / math.sqrt(2 * math.pi)
    return float(sigma**2)


def _consensus(values, tolerance=0.10):
    # A busy frame must not outweigh a whole shot. Ignore unstable subpixel fits.
    valid = [v for v in values if v is not None]
    if len(valid) < math.ceil(2 * len(values) / 3):
        return None
    mid = float(np.median(valid))
    if sum(abs(v - mid) <= max(tolerance, abs(mid) * 0.25) for v in valid) < math.ceil(2 * len(values) / 3):
        return None
    return mid


def _frame_profiles(rgb, region):
    """Bound gradient buffers by working on tiles with a 13 px halo on each side."""
    h, w = rgb.shape[:2]
    if max(h, w) <= 960:
        return _profiles(np.clip(rgb, 0, 1), region)
    # Partition edge centers, not image samples. No seam or double-counted boundary.
    ys = np.linspace(13, h - 13, math.ceil(h / 512) + 1, dtype=int)
    xs = np.linspace(13, w - 13, math.ceil(w / 512) + 1, dtype=int)
    limit = max(96, math.ceil(3000 / ((len(xs) - 1) * (len(ys) - 1))))
    rows = []
    for top, bottom in zip(ys, ys[1:]):
        for left, right in zip(xs, xs[1:]):
            patch = np.s_[top - 13 : bottom + 13, left - 13 : right + 13]
            mask = None if region is None else region[patch]
            if mask is not None and not (mask > 0.5).any():
                continue
            row = _profiles(
                np.clip(rgb[patch], 0, 1), mask, origin=(left - 13, top - 13), frame_shape=(h, w), limit=limit
            )
            if row is not None:
                rows.append(row)
    return tuple(np.concatenate(q) for q in zip(*rows)) if rows else None


def _measure(frames, size, measure_mask=None):
    """Each sampled frame has one vote per effect, including missing measurements."""
    measure_mask = _frames(measure_mask, len(frames), "Match Film Optics", "measure_mask")
    votes = []
    for i in np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int):
        rgb = frames[i, ..., :3].detach().cpu().float().numpy()
        scale = size / max(rgb.shape[:2])
        if min(rgb.shape[:2]) * scale < 32:
            votes.append((None,) * 6)
            continue
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        region = None
        if measure_mask is not None:
            region = _mask_resize(measure_mask[i : i + 1].float(), *rgb.shape[:2])[0].detach().cpu().numpy()
        row = _frame_profiles(rgb, region)
        if row is None:
            votes.append((None,) * 6)
            continue
        wide = row
        # Glow radii scale with the frame. Measure their tails at a common
        # field of view while retaining native pixels for subpixel effects.
        if size > 960:
            small = cv2.resize(rgb, None, fx=960 / size, fy=960 / size, interpolation=cv2.INTER_AREA)
            mask = None if region is None else cv2.resize(region, small.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            wide = _profiles(np.clip(small, 0, 1), mask)
        votes.append(_estimate(row, wide, min(size, 960)))
    tolerances = (0.10, 0.10, 0.25, 0.012, 0.015, 0.10)
    return tuple(_consensus(values, tol) for values, tol in zip(zip(*votes), tolerances))


def _edge_stats(rgb):
    l = rgb @ _LUMA
    lo, hi = rgb[:, :3].mean(1), rgb[:, -3:].mean(1)
    dy = (hi - lo) @ _LUMA
    # Reject textures, crossing edges and narrow lines that return to background.
    clean = (
        (dy > 0.18)
        & (np.abs(np.diff(l, axis=1)).sum(1) < 1.38 * dy)
        & (np.ptp(l[:, :3], axis=1) < 0.05)
        & (np.ptp(l[:, -3:], axis=1) < 0.05)
    )
    neutral = clean & (np.ptp(hi - lo, axis=1) < 0.10) & (dy > 0.30)
    return l, lo, hi, dy, clean, neutral


def _estimate(row, wide, glow_size):
    rgb, r, nx, ny = row
    stats = _edge_stats(rgb)
    l, lo, hi, dy, clean, neutral = stats
    # The area between two normalized step responses gives their signed displacement.
    norm = (rgb[neutral] - lo[neutral, None]) / (hi[neutral, None] - lo[neutral, None])
    offsets = (norm[:, 5:20, 1:2] - norm[:, 5:20, [0, 2]]).sum(1)
    red, blue = (_radial(d, r[neutral], nx[neutral], ny[neutral]) for d in offsets.T)
    edge_variance = _edge_variance(l)

    # Compare color and luma on the SAME transition. This discounts focus and motion blur.
    chroma = rgb - l[..., None]
    direction = hi - lo - dy[:, None]
    colored = clean & (np.linalg.norm(direction, axis=1) > 0.22)
    softness = None
    if colored.sum() >= 32:
        v = direction[colored]
        c = np.einsum("nsc,nc->ns", chroma[colored], v) / (v * v).sum(1)[:, None]
        y = l[colored] / dy[colored, None]
        valid = np.abs(np.diff(c, axis=1)).sum(1) < 1.55
        if valid.sum() >= 24:
            softness = float(np.median(_width2(c[valid]) - _width2(y[valid])))

    bloom = halation = None
    if wide is not None:
        wide_stats = stats if wide is row else _edge_stats(wide[0])
        bloom, halation = _glow(wide[0], wide_stats, glow_size)
    return red, blue, softness, bloom, halation, edge_variance


def _glow(rgb, stats, size):
    l, lo, hi, dy, _, neutral = stats
    # Estimate spill on the *dark* side of a bright step, away from the sharp core.
    # Exclude broad defocus and strongly colored lights that could mimic an emulsion halo.
    lights = (
        neutral
        & (hi.min(1) > 0.74)
        & (lo.max(1) < 0.43)
        & (l[:, 10] < lo @ _LUMA + 0.21 * dy)
        & (l[:, 14] > hi @ _LUMA - 0.21 * dy)
    )
    bloom = halation = None
    if lights.sum() >= 24:
        tail = _linear(rgb[lights, 6:9]).mean(1) - _linear(lo[lights])
        energy = np.maximum(_linear(hi[lights]) @ _LUMA - 0.42, 0.05)
        spill = tail / energy[:, None]
        # Approximate fraction of a bright half-plane reaching the sample band.
        width = size / 640

        def response(sigma):
            def tail(x):
                return math.erfc(x / (math.sqrt(2) * sigma)) * 0.5

            return max(0.025, sum(tail(x) - tail(x + 6) for x in (4, 5, 6)) / 3)

        def estimate(x, sigma):
            values = x / response(sigma)
            median = float(np.median(values))
            if not -0.025 <= median <= 0.35 or np.median(abs(values - median)) > 0.12:
                return None
            return max(0.0, median)

        bloom = estimate(spill[:, 2], 8 * width)
        halation = estimate(spill[:, 0] - spill[:, 2], 4 * width)
    return bloom, halation


def _kernel_sigma(variance):
    # For subpixel Gaussians the sampled kernel has less variance than sigma**2.
    # Invert its actual second moment to keep small corrections effective.
    if variance == 0 or variance >= 1:
        return math.sqrt(variance)
    lo, hi = math.sqrt(variance), 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        kernel = cv2.getGaussianKernel(9, mid).ravel()
        if kernel @ np.arange(-4, 5) ** 2 < variance:
            lo = mid
        else:
            hi = mid
    return hi


def _match(source, target, scale):
    """Add only missing spread. Never sharpen, deconvolve or reverse a measured fringe."""

    def missing(i, limit, floor):
        a, b = source[i], target[i]
        if a is None or b is None:
            return 0.0
        if i < 2:
            d = b - a
            if d * b <= 0 or a * b < 0:
                return 0.0
        else:
            d = max(0.0, b - max(0.0, a))
        if abs(d) < floor:
            return 0.0
        return float(np.clip(d, -limit, limit))

    return _Optics(
        missing(0, 1.5, 0.12) * scale,
        missing(1, 1.5, 0.12) * scale,
        math.sqrt(max(0.0, missing(2, 9.0, 0.25))) * scale,
        missing(3, 0.12, 0.008),
        missing(4, 0.15, 0.012),
        _kernel_sigma(missing(5, 4.0, 0.16) * scale**2),
    )


def _blur(x, sigma):
    # Work at reduced resolution only for wide glow. Bound the Gaussian kernel on large scans.
    h, w = x.shape[:2]
    factor = max(1, math.floor(sigma / 5))
    if factor == 1:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    small = cv2.resize(x, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / factor, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _apply(rgb, settings):
    """One sRGB frame. Keep the original luminance when filtering opponent color."""
    h, w = rgb.shape[:2]
    if settings.softness:
        rgb = _blur(rgb, settings.softness)
    if settings.chroma:
        y = rgb @ _LUMA
        color = _blur(rgb - y[..., None], settings.chroma)
        # Limit chroma along its hue vector so clipping cannot introduce a luma fringe.
        room = np.minimum(y / np.maximum(-color.min(2), 1e-7), (1 - y) / np.maximum(color.max(2), 1e-7))
        out = y[..., None] + color * np.minimum(room, 1.0)[..., None]
        np.clip(out, 0.0, 1.0, out=out)
        del y, color, room
    else:
        # The optical blur already allocated a private buffer.
        out = rgb if settings.softness else rgb.copy()
    for channel, shift in ((0, settings.red), (2, settings.blue)):
        if shift:
            center = ((w - 1) / 2, (h - 1) / 2)
            zoom = 1 + shift / max(math.hypot(*center), 1.0)
            matrix = cv2.getRotationMatrix2D(center, 0.0, max(0.5, zoom))
            out[..., channel] = cv2.warpAffine(
                out[..., channel], matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
    if settings.bloom or settings.halation:
        # Spread only highlight energy, in linear light. Leave constant fields unchanged.
        light = _linear(out)
        hot = np.maximum(light @ _LUMA - 0.42, 0.0)
        if hot.max() > 0:
            unit = max(h, w) / 640
            for strength, width, tint in (
                (settings.bloom, 8.0, (1.0, 1.0, 1.0)),
                (settings.halation, 4.0, (1.0, 0.18, 0.0)),
            ):
                if strength:
                    spill = np.maximum(_blur(hot, width * unit) - hot, 0.0)
                    light += spill[..., None] * (np.asarray(tint, np.float32) * strength)
            light = np.minimum(1.0, light)
            out = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)
    return np.clip(out, 0.0, 1.0, out=out)


def _resolve(
    images,
    film,
    auto_detect,
    red_shift,
    blue_shift,
    chroma_softness,
    bloom,
    halation,
    optical_softness=0.0,
    measure_mask=None,
):
    values = [red_shift, blue_shift, chroma_softness, bloom, halation, optical_softness]
    lines = []
    detected = None
    if auto_detect:
        if film is None:
            raise ValueError("Match Film Optics: connect film or turn off auto_detect for manual settings.")
        size = min(max(images.shape[1:3]), max(film.shape[1:3]))
        source = _measure(images, size, measure_mask)
        target = _measure(film, size, measure_mask)
        if measure_mask is not None:
            lines.append("Measuring inside measure_mask on both shots. Include enough edges in each.")
        measured = _match(source, target, max(images.shape[1:3]) / size)
        # Render with the exact values the controls can store, even for large output frames.
        values = [
            round(max(-8.0, min(8.0, measured.red)), 2),
            round(max(-8.0, min(8.0, measured.blue)), 2),
            round(min(10.0, measured.chroma), 2),
            round(measured.bloom, 2),
            round(measured.halation, 2),
            round(min(10.0, measured.softness), 2),
        ]
        if any(a is not None and b is not None for a, b in zip(source, target)):
            keys = ("red_shift", "blue_shift", "chroma_softness", "bloom", "halation", "optical_softness")
            detected = dict(zip(keys, values), auto_detect=False)
            lines.append("Corrections written to controls. Turn auto_detect back on for a new shot.")
        else:
            lines.append("No reliable measurements. Frames and controls unchanged. auto_detect stays on.")
        lines.append(
            "Edges at %d px long edge. At least two thirds of sampled frames must agree "
            "(up to 8 per shot). Render -> film, then correction." % size
        )
    for i, name in enumerate(("Red shift", "Blue shift", "Chroma softness", "Bloom", "Halation", "Optical softness")):
        mode = "manual" if values[i] else "off"
        if auto_detect:
            a, b = source[i], target[i]
            if a is None or b is None:
                missing = "both inputs" if a is b else "render" if a is None else "film"
                lines.append("%s skipped (no reliable measurement in %s)." % (name, missing))
                continue
            if i in (2, 5):
                a, b = math.sqrt(max(0, a)), math.sqrt(max(0, b))
            mode = "%.3f -> %.3f" % (a, b)
        lines.append("%s (%s)  %.2f%s" % (name, mode, values[i], " px" if i in (0, 1, 2, 5) else ""))
    return _Optics(*values), lines, detected


class MatchFilmOptics(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompMatchFilmOptics",
            display_name="FilmComp: Match Film Optics",
            category="FilmComp/Grade",
            **REPORTING,
            search_aliases=["chromatic aberration", "optical softness", "color bleed", "halation", "bloom", "lens"],
            description="Match a generated shot to an sRGB film scan after tone matching and before grain. "
            "Estimates one correction for the shot. Unreliable effects are skipped in auto mode.",
            inputs=[
                io.Image.Input("images", tooltip="Generated or composited sRGB frames, at delivery framing."),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Mix with the original. Zero bypasses analysis and processing.",
                ),
                io.Boolean.Input(
                    "auto_detect",
                    default=True,
                    tooltip="Measure the shot, replace the six effect values and switch off for tuning. "
                    "Unmeasurable effects are set to zero. Turn on again for a new shot.",
                ),
                io.Float.Input(
                    "red_shift",
                    default=0.0,
                    min=-8.0,
                    max=8.0,
                    step=0.01,
                    tooltip="Red displacement at the corners in pixels. Positive is outward.",
                ),
                io.Float.Input(
                    "blue_shift",
                    default=0.0,
                    min=-8.0,
                    max=8.0,
                    step=0.01,
                    tooltip="Blue displacement at the corners in pixels. Positive is outward.",
                ),
                io.Float.Input(
                    "chroma_softness",
                    default=0.0,
                    min=0.0,
                    max=10.0,
                    step=0.01,
                    tooltip="Extra color blur in pixels, preserving luminance. Zero is off.",
                ),
                io.Float.Input(
                    "bloom",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Broad neutral highlight glow. Zero is off.",
                ),
                io.Float.Input(
                    "halation",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Narrow warm highlight spill. Zero is off.",
                ),
                io.Float.Input(
                    "optical_softness",
                    default=0.0,
                    min=0.0,
                    max=10.0,
                    step=0.01,
                    tooltip="Extra blur across all channels in output pixels. Matches edge softness without sharpening.",
                ),
                io.Image.Input("film", optional=True, tooltip="Reference shot for auto settings. Use a single take."),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Output coverage. Include room for halos around the insert. "
                    "Black preserves the input exactly. This mask does not affect detection.",
                ),
                io.Mask.Input(
                    "measure_mask",
                    optional=True,
                    tooltip="Auto detection only. Sample edges where this mask exceeds 0.5 on both inputs. "
                    "Use a broad region around both subjects, one mask or one per frame. "
                    "Use mask separately to limit the output.",
                ),
            ],
            outputs=[io.Image.Output(display_name="images"), io.String.Output(display_name="report")],
        )

    @classmethod
    def fingerprint_inputs(cls, auto_detect=False, **kwargs):
        # Re-enabling detection must trigger a fresh widget update even for a cached shot.
        return float("nan") if auto_detect else None

    @classmethod
    def execute(
        cls,
        images,
        strength,
        auto_detect,
        red_shift,
        blue_shift,
        chroma_softness,
        bloom,
        halation,
        optical_softness=0.0,
        film=None,
        mask=None,
        measure_mask=None,
    ) -> io.NodeOutput:
        if strength == 0:
            text = "Match Film Optics bypassed (strength 0)."
            return io.NodeOutput(images, text, ui={"text": (text,)})
        n, h, w = images.shape[:3]
        mask = _frames(mask, n, "Match Film Optics", "mask")
        settings, lines, detected = _resolve(
            images,
            film,
            auto_detect,
            red_shift,
            blue_shift,
            chroma_softness,
            bloom,
            halation,
            optical_softness,
            measure_mask,
        )
        out = images
        if settings != _Optics():
            out = torch.empty_like(images)
            progress = comfy.utils.ProgressBar(n)
            for i in range(n):
                src = images[i, ..., :3]
                rgb = src.detach().cpu().float().numpy()
                changed = torch.from_numpy(_apply(rgb, settings)).to(src)
                mix = strength
                if mask is not None:
                    mix = _mask_resize(mask[i : i + 1].float(), h, w)[0].to(src).clamp(0, 1)[..., None] * strength
                out[i, ..., :3] = changed if mask is None and strength == 1 else torch.lerp(src, changed, mix)
                out[i, ..., 3:] = images[i, ..., 3:]
                progress.update(1)
        lines.append("Output mix %.0f%%." % (100 * strength))
        text = "\n".join(lines)
        ui_out = {"text": (text,)}
        if detected:
            ui_out["filmcomp_detected"] = (detected,)
        return io.NodeOutput(out, text, ui=ui_out)


NODES = [MatchFilmOptics]
