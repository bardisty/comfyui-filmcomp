"""Transfer cast lighting independently of the rendered ground texture."""
import torch
import torch.nn.functional as F

import comfy.model_management
from comfy_api.latest import io, ui
from .ops import REPORTING, _Progress, _blur, _dilate, _frames, _longer, _mask_resize, _resize, _spans


# How a shadow under a clear sky filters red, green and blue: each channel's light is the overall light to the power
# 1 + tint * SKY. Measured at White Sands (Example 04's clip), where it holds from the core to the soft edge.
SKY = (0.12, 0.01, -0.31)


def _linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0).pow(2.4))


def _srgb(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0).pow(1 / 2.4) - 0.055)


def _soft(m, grow, sigma):
    return _blur(_dilate(m, grow)[:, None], sigma)[:, 0].clamp(0, 1)


def _density(rgb, shadow, exclude, radius, softness):
    # Estimate incident light from unshadowed neighbors. Normalize at borders and
    # around occluders. A fully masked neighborhood provides no lighting evidence.
    lin = _linear(rgb)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    free = 1 - _dilate(torch.maximum(shadow, exclude), 3)
    samples = torch.stack((y * free, free), 1)
    for axis in [(1, 2 * radius + 1), (2 * radius + 1, 1)]:
        samples = F.avg_pool2d(samples, axis, 1, (axis[0] // 2, axis[1] // 2))
    light, weight = samples.unbind(1)
    base = light / weight.clamp_min(1e-6)
    # Suppress fine texture before dividing. Extend density to the contact edge
    # from visible ground rather than reading the color of a boot.
    ground = 1 - exclude
    obs, ref = _blur(torch.stack((y * ground, base * ground), 1), softness).unbind(1)
    loss = (1 - obs / ref.clamp_min(1e-5)).clamp(0, 1)
    valid = (weight > 0.01) & (ref > 1e-5)
    return loss * valid * _soft(shadow, int(softness > 0), softness) * ground


def _tinted(factor, tint):
    if tint == 0:
        return factor[..., None]
    return factor[..., None] ** (1 + tint * factor.new_tensor(SKY))


def _apply(rgb, density, strength, tint=0.0):
    if strength == 0:
        return rgb
    factor = (1 - density * strength).clamp(0, 1)
    if rgb.device.type == "cpu":
        active = factor < 1
        if not bool(active.any()):
            return rgb
        if not bool(active.all()):
            out = rgb.clone()
            out[active] = _srgb(_linear(rgb[active]) * _tinted(factor[active], tint))
            return out
    return torch.where(factor[..., None] == 1, rgb, _srgb(_linear(rgb) * _tinted(factor, tint)))


def _mask(node, m, n, h, w, name):
    return _mask_resize(_frames(m, n, node, name).float(), h, w).clamp(0, 1)


class ShadowExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompShadowExtract", display_name="FilmComp: Shadow Extract",
            category="FilmComp/Plate", **REPORTING,
            search_aliases=["filmcomp", "cast shadow", "shadow matte", "shadow pass", "extract shadow"],
            description="Estimate a cast shadow's fractional light loss from sRGB frames. "
                        "Use a loose shadow track on a similarly lit surface. Exclude the subject.",
            inputs=[
                io.Image.Input("render", tooltip="The frames whose shadow to measure, such as an H3 render of the new person."),
                io.Mask.Input("shadow_mask", tooltip="Where the shadow falls. A loose mask is fine (SAM 3 'shadow')."),
                io.Mask.Input("exclude_mask", optional=True, tooltip="Foreground, including shoes and legs."),
                io.Int.Input("radius", default=40, min=2, max=256,
                             tooltip="Distance in pixels to sample lit ground. Reach beyond the shadow."),
                io.Float.Input("softness", default=1.5, min=0, max=16, step=0.25,
                               tooltip="Suppress rendered texture and soften the edge in pixels."),
            ],
            outputs=[io.Mask.Output(display_name="density", tooltip="0 preserves light, 1 blocks all light.")])

    @classmethod
    def execute(cls, render, shadow_mask, radius, softness, exclude_mask=None):
        n, h, w = render.shape[:3]
        dev = comfy.model_management.get_torch_device()
        node = "Shadow Extract"
        longer = _longer(n, shadow_mask=shadow_mask, exclude_mask=exclude_mask)
        mask = _mask(node, shadow_mask, n, h, w, "shadow_mask")
        exclude = _mask(node, exclude_mask, n, h, w, "exclude_mask") if exclude_mask is not None else None
        out = torch.empty((n, h, w), dtype=torch.float32, device="cpu")
        for s, e in _spans(n, _Progress(n)):
            b = slice(s, e)
            m = mask[b].to(dev)
            fg = exclude[b].to(dev) if exclude is not None else torch.zeros_like(m)
            out[b] = _density(render[b, ..., :3].to(dev).float(), m, fg, radius, softness).cpu()
        info = "\n".join(["%d frames at %dx%d\nthe shadow covers %.1f%% of the frame on average and blocks up to %.0f%% of "
                          "the light" % (n, w, h, 100 * float((out > 0.01).float().mean()), 100 * float(out.max())),
                          *longer])
        if not bool(mask.any()):
            info = "WARNING: shadow_mask is empty, so there is no shadow.\n" + info
        elif not bool(out.any()):
            info = ("WARNING: no shadow was found under shadow_mask. Raise radius until it reaches lit ground, and check "
                    "exclude_mask.\n") + info
        return io.NodeOutput(out, ui=ui.PreviewText(info))


class ShadowComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompShadowComposite", display_name="FilmComp: Shadow Composite",
            category="FilmComp/Plate", **REPORTING,
            search_aliases=["filmcomp", "cast shadow", "add shadow", "transfer shadow", "remove shadow"],
            description="Restore the old shadow from a motion-matched clean plate, then multiply the new "
                        "shadow into the footage in linear light. Feed the result behind the replacement.",
            inputs=[
                io.Image.Input("original", tooltip="sRGB footage or an already clean background."),
                io.Mask.Input("density", tooltip="Light loss from Shadow Extract."),
                io.Mask.Input("remove_mask", optional=True, tooltip="Area to restore, including the old shadow."),
                io.Image.Input("clean_plate", optional=True, tooltip="Temporal Clean Plate with the old shadow removed."),
                io.Mask.Input("valid", optional=True, tooltip="Temporal Clean Plate validity. Unseen areas keep the source."),
                io.Float.Input("strength", default=1.0, min=0, max=2, step=0.05,
                               tooltip="How dark the shadow gets. 1 keeps the measured light loss. 0 adds no shadow."),
                io.Float.Input("feather", default=1.5, min=0, max=16, step=0.25,
                               tooltip="Softness of the repair edge. Grow the clean plate beyond this edge."),
                io.Float.Input("tint", default=0.0, min=0, max=2, step=0.05, optional=True,
                               tooltip="Blue skylight in the shadow. 0 is neutral gray. 1 matches a real shadow under a "
                                       "clear desert sky. Leave it at 0 indoors or under clouds."),
            ],
            outputs=[io.Image.Output(display_name="shadowed_plate", tooltip="The footage with the new shadow, for the background "
                                                                             "of Replacement Composite.")])

    @classmethod
    def execute(cls, original, density, strength, feather, remove_mask=None, clean_plate=None, valid=None, tint=0.0):
        if (remove_mask is None) != (clean_plate is None) or (valid is not None and clean_plate is None):
            raise ValueError("Shadow Composite needs remove_mask and clean_plate together for a repair.")
        n, h, w = original.shape[:3]
        dev = comfy.model_management.get_torch_device()
        node = "Shadow Composite"
        longer = _longer(n, density=density, remove_mask=remove_mask, clean_plate=clean_plate, valid=valid)
        density = _mask(node, density, n, h, w, "density")
        if clean_plate is not None:
            clean_plate = _frames(clean_plate, n, node, "clean_plate")
            remove_mask = _mask(node, remove_mask, n, h, w, "remove_mask")
            if valid is not None:
                valid = _mask(node, valid, n, h, w, "valid")
        out = torch.empty((n, h, w, 3), dtype=original.dtype, device="cpu")
        for s, e in _spans(n, _Progress(n)):
            b = slice(s, e)
            source = original[b, ..., :3].to(dev).float()
            if clean_plate is not None:
                patch = _resize(clean_plate[b, ..., :3].to(dev).float(), h, w)
                a = _soft(remove_mask[b].to(dev), round(2 * feather), feather)
                if valid is not None:
                    a *= valid[b].to(dev)
                source = torch.lerp(source, patch, a[..., None])
            out[b] = _apply(source, density[b].to(dev), strength, tint).cpu()
        info = "\n".join(["%d frames at %dx%d%s" % (n, w, h, ", old shadow repaired" if clean_plate is not None else ""),
                          *longer])
        if not bool(density.any()):
            info = "WARNING: density is empty, so no shadow was added.\n" + info
        return io.NodeOutput(out, ui=ui.PreviewText(info))


NODES = [ShadowExtract, ShadowComposite]
