"""Transfer interior luminance detail while preserving the underlying shot."""
import torch
import torch.nn.functional as F

import comfy.model_management
from comfy_api.latest import io, ui
from .composite import _holdout_error, _holdout_weights, _past_the_end
from .ops import REPORTING, _Progress, _blur, _dilate, _frames, _longer, _mask_resize, _max_square, _resize, _spans


def _luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _motion(y, start, count):
    """Local temporal change, with one neighboring frame of context on each side."""
    y = _blur(y[:, None], 1.5)[:, 0]
    delta = (y[1:] - y[:-1]).abs()
    zero = torch.zeros_like(y[:1])
    change = torch.maximum(torch.cat((zero, delta)), torch.cat((delta, zero)))
    return _blur(change[start:start + count, None], 2.0)[:, 0]


def _weight(base, refined, mask, inset, edge_protection, motion_protection, change):
    # A soft ramp entirely inside the eroded silhouette. Never blur the mask outward.
    inside = 1 - _dilate(1 - mask, inset)
    ramp = _blur(inside[:, None], 1.5)[:, 0]
    weight = inside * ((ramp - 0.5) * 2).clamp(0, 1)
    if edge_protection:
        # The derivative of the difference is the signed gradient mismatch. This
        # catches a shifted edge on both sides, including opposite contrast edges.
        diff = _blur((refined - base)[:, None], 1.0)
        p = F.pad(diff, (1, 1, 1, 1), mode="replicate")
        dx = p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]
        dy = p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]
        error = _max_square(dx.square() + dy.square(), 3)
        agreement = _blur(torch.exp(-error / 0.075**2), 1.0)[:, 0]
        weight *= 1 - edge_protection * (1 - agreement)
    if motion_protection:
        weight *= 1 - motion_protection * (change / 0.15).clamp(0, 1)
    return weight.clamp(0, 1)


class DetailComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompDetailComposite", display_name="FilmComp: Detail Composite",
            category="FilmComp/Composite", **REPORTING,
            search_aliases=["filmcomp", "face detail", "refine", "blend detail", "high frequency", "sharpen face"],
            description="Blend fine luminance detail from an aligned refinement into the original figure. "
                        "Preserve the base silhouette, color and broad shading. Preview weight as a mask.",
            inputs=[
                io.Image.Input("original", tooltip="Composite before refinement, with the outline to keep."),
                io.Image.Input("refined", tooltip="Refined frames pasted back into the same coordinates."),
                io.Mask.Input("mask", tooltip="Region covered by the pasted refinement."),
                io.Mask.Input("limit_mask", optional=True, tooltip="Original subject matte. Intersected before inset."),
                io.Float.Input("strength", default=0.85, min=0, max=1, step=0.05,
                               tooltip="Maximum fraction of original fine detail replaced."),
                io.Float.Input("radius", default=1.6, min=0.25, max=8, step=0.05,
                               tooltip="Gaussian separation radius in pixels. Smaller transfers finer texture only."),
                io.Int.Input("inset", default=6, min=0, max=64,
                             tooltip="Protect this many pixels inside the matte before feathering inward."),
                io.Float.Input("edge_protection", default=1.0, min=0, max=1, step=0.05,
                               tooltip="Reject contours that disagree in position, direction or contrast."),
                io.Float.Input("motion_protection", default=0.75, min=0, max=1, step=0.05,
                               tooltip="Reduce transfer where neighboring base frames change rapidly. "
                                       "Use zero for unrelated stills."),
                io.Mask.Input("face_mask", optional=True,
                              tooltip="Visible face in original frame coordinates. Empty frames retain the original."),
                io.String.Input("holdout_frames", optional=True, default="",
                                tooltip="Frames to leave untouched, counted from 0, for example 10-18, 25."),
                io.Int.Input("holdout_fade", optional=True, default=2, min=0, max=60, advanced=True,
                             tooltip="Transition frames outside each protected range."),
            ],
            outputs=[io.Image.Output(display_name="composite", tooltip="The original with the finer detail blended in."),
                     io.Mask.Output(display_name="weight", tooltip="Actual blend weight. Black preserves the base.")])

    @classmethod
    def validate_inputs(cls, holdout_frames=""):
        return _holdout_error(holdout_frames) or True

    @classmethod
    def execute(cls, original, refined, mask, strength, radius, inset, edge_protection,
                motion_protection, limit_mask=None, face_mask=None, holdout_frames="", holdout_fade=2):
        n, h, w = original.shape[:3]
        longer = _longer(n, refined=refined, mask=mask, limit_mask=limit_mask, face_mask=face_mask)
        refined = _frames(refined, n, "Detail Composite", "refined")
        mask = _frames(mask, n, "Detail Composite", "mask")
        limit_mask = _frames(limit_mask, n, "Detail Composite", "limit_mask")
        face_mask = _frames(face_mask, n, "Detail Composite", "face_mask")
        fades = _holdout_weights(n, holdout_frames, holdout_fade) if holdout_frames.strip() else None
        dev = comfy.model_management.get_torch_device()
        if strength == 0:
            return io.NodeOutput(original[..., :3].cpu().clone(), torch.zeros((n, h, w), device="cpu", dtype=torch.float32),
                                 ui=ui.PreviewText("Detail Composite bypassed (strength 0)."))
        out = torch.empty((n, h, w, 3), device="cpu", dtype=original.dtype)
        weights = torch.empty((n, h, w), device="cpu", dtype=torch.float32)
        prev_y = None
        for s, e in _spans(n, _Progress(n)):
            rgb = original[s:e, ..., :3].to(dev).float()
            base = _luma(rgb)
            detail = _luma(_resize(refined[s:e, ..., :3].to(dev).float(), h, w))
            m = _mask_resize(mask[s:e].to(dev).float(), h, w).clamp(0, 1)
            if limit_mask is not None:
                m *= _mask_resize(limit_mask[s:e].to(dev).float(), h, w).clamp(0, 1)
            if face_mask is not None:
                # Discard weak segmentation tails before the inward feather.
                m *= (_mask_resize(face_mask[s:e].to(dev).float(), h, w) > 0.5).float()
            change = None
            if motion_protection:
                parts = []
                start_off = 0
                if prev_y is not None:
                    parts.append(prev_y)
                    start_off = 1
                parts.append(base)
                if e < n:
                    parts.append(_luma(original[e:e + 1, ..., :3].to(dev).float()))
                context = torch.cat(parts, dim=0)
                change = _motion(context, start_off, e - s)
                prev_y = base[-1:]
            weight = strength * _weight(base, detail, m, inset, edge_protection, motion_protection, change)
            if fades is not None:
                weight *= fades[s:e, None, None].to(dev)
            delta = detail - base
            high = delta - _blur(delta[:, None], radius)[:, 0]
            result = (rgb + (weight * high)[..., None]).clamp(0, 1)
            out[s:e] = torch.where(weight[..., None] > 0, result, rgb).cpu()
            weights[s:e] = weight.cpu()
        info = "\n".join(["%d frames at %dx%d\ndetail reaches %.1f%% of the frame on average"
                          % (n, w, h, 100 * float((weights > 0.01).float().mean())), *longer])
        info = _past_the_end(n, holdout_frames) + info
        if not bool(mask.any()):
            info = "WARNING: mask is empty, so nothing was blended.\n" + info
        elif not bool(weights.any()):
            info = ("WARNING: nothing was blended. limit_mask, face_mask, inset, the protections or holdout_frames leave "
                    "none of the mask.\n") + info
        return io.NodeOutput(out, weights, ui=ui.PreviewText(info))


NODES = [DetailComposite]
