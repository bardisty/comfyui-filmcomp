"""Measure a reference once and adapt the finishing passes to each new shot."""
import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from . import look, optics, profile_grain
from .ops import BATCH, REPORTING, REPORT_TIP, _frames, _longer, _mask_resize
from .profile_io import CATEGORY, COLOR_SAMPLES, COLOR_STEPS, FORMAT, OPTICS, VERSION, FilmProfile, validate


def _check(images, name):
    if images.ndim != 4 or min(images.shape) == 0 or images.shape[-1] not in (3, 4):
        raise ValueError(f"{name} needs a nonempty batch of RGB or RGBA images.")


def _palette(sample):
    rgb = sample.reshape(-1, 3)[::7]
    y = look._luma(rgb).clamp(0, 1)
    cast, valid = look._chroma_bands(rgb, y)
    colors, tones = _sample_colors(rgb, y)
    return {"cast": cast.tolist(), "valid": valid.tolist(),
            "spread": look._spread(rgb, y, look._fill_bands(cast, valid)), "floor": look._hue_floor(sample),
            "colors": colors, "tones": tones}


def _sample_colors(rgb, y):
    """The colors of each luma band's mid-tones, evenly sampled in order of color, so that a rare color keeps its share:
    per band up to COLOR_SAMPLES of them, as chroma along look._chroma_axes in COLOR_STEPS per 8-bit code. Only how
    often a color occurs, never where. And each band's share of the mid-tones."""
    mid = (y > 0.05) & (y < 0.95)
    band = look._band_index(y[mid]).cpu()
    at = ((rgb - y[:, None])[mid] @ look._chroma_axes().T.to(rgb)).cpu() * 255
    limit = 255 * COLOR_STEPS
    at = (at * COLOR_STEPS).round().long().clamp(-limit, limit)
    colors = []
    for b in range(look.COLOR_BANDS):
        order = torch.sort((at[band == b] @ torch.tensor([2 * limit + 1, 1]))).values
        if len(order) > COLOR_SAMPLES:
            order = order[torch.linspace(0, len(order) - 1, COLOR_SAMPLES).round().long()]
        u = torch.div(order + limit, 2 * limit + 1, rounding_mode="floor")
        colors.append([u.tolist(), (order - u * (2 * limit + 1)).tolist()])
    return colors, (torch.bincount(band, minlength=look.COLOR_BANDS) / max(len(band), 1)).tolist()


def _sampled_colors(palette, dev):
    """A profile's colors as look._match_palette takes them: _chroma_shares, and _hue_bands around any base color."""
    chroma = [torch.tensor(c, dtype=torch.float32).T @ look._chroma_axes() / (255 * COLOR_STEPS)
              for c in palette["colors"]]
    tones = palette["tones"]

    def pixels(counts):
        """Pixels of these colors, in the middle of each band's luma: so many per band."""
        rgb, y = [], []
        for b, (c, count) in enumerate(zip(chroma, counts)):
            if len(c) and count:
                luma = (b + 0.5) / look.COLOR_BANDS
                rgb.append(luma + c[torch.linspace(0, len(c) - 1, count).round().long()])
                y.append(torch.full((count,), luma))
        return (torch.cat(rgb), torch.cat(y)) if rgb else (torch.zeros(0, 3), torch.zeros(0))

    shares = look._chroma_shares(*pixels([len(c) for c in chroma]))[0]
    rgb, y = (v.to(dev) for v in pixels([round(20000 * t) for t in tones]))
    return (shares, torch.tensor(tones)), lambda base: look._hue_bands(rgb, y, base)


def _color_fit(palette, render, strength):
    dev = render.device
    if "colors" in palette:
        shares, hues = _sampled_colors(palette, dev)
    else:       # version 1: the deviations from the medians in "cast", per hue
        bands = [torch.tensor(b, device=dev, dtype=torch.float32) for b in palette["hues"]]
        shares, hues = None, lambda base: (bands, sum(map(len, bands)))
    return look._match_palette(torch.tensor(palette["cast"], device=dev, dtype=torch.float32),
                               torch.tensor(palette["valid"]), palette["spread"], palette["floor"], shares, hues,
                               render, strength)


def _lens_fit(images, profile):
    # Measure at a common long edge. Shifts are distances and softness measurements are variances.
    edge = min(max(profile["width"], profile["height"]), profile_grain.MAX_EDGE)
    long_side = max(images.shape[1:3])
    size = min(edge, long_side)
    ratio = size / edge
    powers = (1, 1, 2, 0, 0, 2)
    target = [None if profile["optics"][k] is None else profile["optics"][k] * ratio**power
              for k, power in zip(OPTICS, powers)]
    source = optics._measure(images, size)
    values = optics._corrections(source, target, long_side / size)
    names = ("red shift", "blue shift", "chroma softness", "bloom", "halation", "softness")
    missing = [k for k, a, b in zip(names, source, target) if a is None or b is None]
    applied = [f"{k} {v:.2f}" + ("" if k in ("bloom", "halation") else " px")
               for k, v in zip(names, values) if v]
    lines = ["Optics added " + ", ".join(applied) if applied else "Optics unchanged."]
    if missing:
        lines.append("Insufficient edge evidence for " + ", ".join(missing) + ".")
    return optics._Optics(*values), lines


def _summary(p):
    low, _, high, _ = p["tone"]
    lines = [f"{p['frames']} reference frames at {p['width']} x {p['height']}.",
             f"Black {low:.3f}, highlights {high:.3f}. Color measured in {sum(p['color']['valid'])}/8 tone bands."]
    if high - low < 0.001:
        lines.append("WARNING: Too little reference contrast for tone matching.")
    if p["color"]["spread"] is not None:
        lines.append(f"Midtone chroma {255 * p['color']['spread']:.2f} (8-bit levels).")
    lens = p["optics"]
    reliable = [k.replace("_", " ") for k, v in lens.items() if v is not None]
    lines.append("Measured " + ", ".join(reliable) + "." if reliable else "No reliable optics measurements.")
    if p["grain_mode"] == "per frame" and min(p["width"], p["height"]) < 160:
        lines.append("WARNING: Per-frame grain on a small reference can include picture detail.")
    if p["grain"]:
        stats = p["grain"][0]
        lines.append(f"Grain ({p['grain_mode']}) at {stats['edge']} px. RGB average by size (fine, medium, coarse).")
        for name, row in zip(profile_grain.TONES, stats["levels"]):
            values = ", ".join(f"{sum(b)/3:.2f}" for b in row) if row else "too few samples"
            lines.append(f"  {name}  {values}")
    elif p["grain_mode"] != "off":
        lines.append("WARNING: No usable grain samples. Try a longer shot with flat, unclipped areas.")
    else:
        lines.append("Grain analysis off.")
    return "\n".join(lines)


def _measure_reference(film, grain_mode, *, tone=True, color=True, lens=True, render_edge=0):
    """Analyze Film requests every field. Finish Shot only needs the enabled passes."""
    n, h, w = film.shape[:3]
    if grain_mode == "auto":
        grain_mode = "moving" if n > 1 else "per frame"
    progress = comfy.utils.ProgressBar(3)
    data = {"format": FORMAT, "version": VERSION, "width": w, "height": h, "frames": n, "grain_mode": grain_mode}
    if tone or color:
        sample = look._sample(film).clamp(0, 1)
        if tone:
            data["tone"] = look._tone_points(look._luma(sample).clamp(0, 1))
        if color:
            data["color"] = _palette(sample)
        del sample
    progress.update(1)
    if lens:
        edge = min(max(h, w), profile_grain.MAX_EDGE)
        data["optics"] = dict(zip(OPTICS, optics._measure(film, edge)))
    progress.update(1)
    data["grain"] = [] if grain_mode == "off" else profile_grain.measure_scales(film, grain_mode == "moving", render_edge)
    progress.update(1)
    return data


class AnalyzeFilm(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompAnalyzeFilm", display_name="FilmComp: Analyze Film", category=CATEGORY,
            search_aliases=["filmcomp", "measure reference", "create film profile", "analyse film"],
            description="Measure the tone, color, optics and grain of one sRGB reference shot. Connect the profile "
                        "to Finish Shot, Apply Film Profile or Save Film Profile. The profile contains no source frames.",
            inputs=[
                io.Image.Input("film", tooltip="One continuous film shot. Similar subject matter and lighting work best."),
                io.Combo.Input("grain_mode", options=["auto", "per frame", "off"], default="auto",
                               tooltip="Auto measures moving grain in video and spatial grain on a still. Per frame "
                                       "includes frozen texture and may mistake fine picture detail for grain."),
            ],
            outputs=[FilmProfile.Output(display_name="profile", tooltip="The film's measurements, for Apply Film Profile, Finish Shot, "
                                                                            "Finish Video, Check Shot or Save Film Profile."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)], **REPORTING,
        )

    @classmethod
    def execute(cls, film, grain_mode="auto"):
        _check(film, "Analyze Film")
        profile = _measure_reference(film, grain_mode)
        report = _summary(validate(profile))
        return io.NodeOutput(profile, report, ui={"text": (report,)})


def _batches(images, *, progress=True):
    # The color pass holds several RGB intermediates. Keep at most one 4K frame in flight.
    step = max(1, min(BATCH, 8_000_000 // (images.shape[1] * images.shape[2])))
    bar = comfy.utils.ProgressBar(len(images)) if progress else None
    for i in range(0, len(images), step):
        comfy.model_management.throw_exception_if_processing_interrupted()
        batch = images[i:i + step, ..., :3]
        yield batch
        if bar is not None:
            bar.update(len(batch))


def _grade_fit(images, profile, tone_strength, color_strength, lines):
    lut = color = None
    if not tone_strength and not color_strength:
        return
    sample = look._sample(images)
    if tone_strength:
        points = profile["tone"]
        if points[2] - points[0] < 0.001:
            lines.append("WARNING: Tone unchanged. The reference has too little contrast.")
        else:
            lut, info = look._tone_from_points(points, look._luma(sample))
            lines.append("Tone " + info)
            sample = look.MatchFilmLook._grade(sample, lut, tone_strength)
    if color_strength:
        color, info = _color_fit(profile["color"], sample, color_strength)
        lines.append("Color " + info)
    if color is None and lut is None:
        return
    dev = sample.device

    def apply(batch):
        src = batch.to(dev).float()
        x = look.MatchFilmLook._grade(src, lut, tone_strength) if lut is not None else src
        if color is not None:
            x = look._apply_color(x, *color, src)
        batch.copy_(x.clamp(0, 1))

    return apply


def _grade(images, profile, tone_strength, color_strength, lines):
    apply = _grade_fit(images, profile, tone_strength, color_strength, lines)
    if apply is not None:
        for batch in _batches(images):
            apply(batch)


def _apply_lens(images, settings, strength, *, progress=True):
    if settings == optics._Optics():
        return
    dev = comfy.model_management.get_torch_device()
    for batch in _batches(images, progress=progress):
        src = batch.to(dev).float()
        result = optics._apply_torch(src.movedim(-1, 1), settings).movedim(1, -1)
        batch.copy_(src.lerp(result, strength))


def _lens(images, profile, strength, lines):
    settings, info = _lens_fit(images, profile)
    lines.extend(info)
    _apply_lens(images, settings, strength)


def _grain(images, profile, strength, seed):
    if not profile["grain"]:
        return "Grain skipped. No grain data in the profile."
    return profile_grain.add_missing(images, profile["grain"], profile["grain_mode"] == "moving", strength, seed)


def _mix(images, out, strength, mask):
    """Blend the finished RGB once, preserving the original alpha and soft mask edges."""
    if strength == 1 and mask is None:
        return
    h, w = images.shape[1:3]
    for i in range(0, len(images), BATCH):
        mix = strength
        if mask is not None:
            mix = _mask_resize(mask[i:i + BATCH].float(), h, w).clamp(0, 1)[..., None].to(images) * strength
        batch = out[i:i + BATCH, ..., :3]
        batch.copy_(torch.lerp(images[i:i + BATCH, ..., :3], batch, mix))


class ApplyFilmProfile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompApplyFilmProfile", display_name="FilmComp: Apply Film Profile", category=CATEGORY,
            search_aliases=["filmcomp", "match profile", "apply film look"],
            description="Match a new shot to a measured profile. Fits tone and color to the shot, adds missing optics "
                        "and grain, then blends the result through the optional mask. Keeps the original size and length.",
            inputs=[
                io.Image.Input("images", tooltip="The shot to finish, in display-referred RGB."),
                FilmProfile.Input("profile", tooltip="From Analyze Film or Load Film Profile."),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Overall output mix."),
                io.Float.Input("tone_strength", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Match the film's contrast, black level and highlights. Zero keeps the shot's tone."),
                io.Float.Input("color_strength", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="Match cast and saturation. Set to zero to keep the shot's colors."),
                io.Float.Input("optics_strength", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Add the softness, color shifts, bloom and halation that the shot lacks. Zero "
                                       "skips them."),
                io.Float.Input("grain_strength", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Scale the added grain. Use zero if a separate grain pass follows."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=False,
                             tooltip="Seed for the new grain. Keep it fixed when comparing adjustments."),
                io.Mask.Input("mask", optional=True, tooltip="Blend the result over the input. White applies the "
                             "profile, black preserves the input. Measurements always use the whole shot."),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The shot with the film's look."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)], **REPORTING,
        )

    @classmethod
    def execute(cls, images, profile, strength=1.0, tone_strength=1.0, color_strength=0.5, optics_strength=1.0,
                grain_strength=1.0, seed=0, mask=None):
        _check(images, "Apply Film Profile")
        validate(profile)
        n, h, w = images.shape[:3]
        if mask is not None and mask.ndim == 2:
            mask = mask[None]
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Apply Film Profile", "mask")
        if not strength or not any((tone_strength, color_strength, optics_strength, grain_strength)):
            text = "Apply Film Profile bypassed."
            return io.NodeOutput(images, text, ui={"text": (text,)})
        lines = [f"{n} frames at {w} x {h}. Output mix {strength:.0%}" + (" through mask." if mask is not None else "."),
                 *longer]
        # Each pass measures the previous pass's result. Never modify an upstream batch shared by other branches.
        out = images.clone()
        _grade(out, profile, tone_strength, color_strength, lines)
        if optics_strength:
            _lens(out, profile, optics_strength, lines)
        if grain_strength:
            lines.append(_grain(out, profile, grain_strength, seed))
        _mix(images, out, strength, mask)
        text = "\n".join(lines)
        return io.NodeOutput(out, text, ui={"text": (text,)})


NODES = [AnalyzeFilm, ApplyFilmProfile]
