"""Mattes: pick the tracked person, strength masks for region refines."""
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .ops import BATCH, REPORTING, _blur, _dilate, _frames, _mask_resize

CATEGORY = "FilmComp/Matte"


def _mouth_in_head(mouth, head):
    """SAM3's 'mouth' sometimes lands on the glasses or eyes. Keep only mouth pixels in the lower part of each frame's
    head (below 55% of its height, within the middle 70% of its width); if none are left, use an ellipse where a mouth
    sits in that head. mouth, head [B, H, W] 0/1 -> [B, H, W]."""
    out = torch.zeros_like(mouth)
    yy = torch.arange(mouth.shape[1], device=mouth.device, dtype=torch.float32)[:, None]
    xx = torch.arange(mouth.shape[2], device=mouth.device, dtype=torch.float32)[None]
    for i in range(mouth.shape[0]):
        ys, xs = torch.nonzero(head[i] > 0, as_tuple=True)
        if len(ys) < 50:
            out[i] = mouth[i]
            continue
        y0, y1 = float(ys.min()), float(ys.max())
        x0, x1 = float(torch.quantile(xs.float(), 0.02)), float(torch.quantile(xs.float(), 0.98))
        hh, ww = y1 - y0, x1 - x0
        zone = ((yy >= y0 + 0.55 * hh) & (yy <= y1) & (xx >= x0 + 0.15 * ww) & (xx <= x1 - 0.15 * ww)).float()
        m = mouth[i] * zone
        if float(m.sum()) < 0.002 * hh * ww:
            cy, cx = y0 + 0.76 * hh, (x0 + x1) / 2
            m = ((((yy - cy) / (0.09 * hh)) ** 2 + ((xx - cx) / (0.2 * ww)) ** 2) <= 1).float()
        out[i] = m
    return out


def _eyes_band(head):
    """Rows of each frame's head across the eyes and glasses: 37% to 62% of the head's height from its top (hair
    included), full width. head [B, H, W] 0/1 -> [B, H, W] 0/1."""
    out = torch.zeros_like(head)
    for i in range(head.shape[0]):
        ys = torch.nonzero(head[i].amax(1) > 0, as_tuple=True)[0]
        if len(ys) < 10:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        out[i, y0 + int(0.37 * (y1 - y0)):y0 + int(0.62 * (y1 - y0)) + 1] = 1
    return out


class PickTrackedPerson(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompPickTrackedPerson",
            display_name="FilmComp: Pick Tracked Person",
            search_aliases=["filmcomp", "sam3 pick", "select object", "pick mask", "matte"],
            category=CATEGORY,
            **REPORTING,
            description="From a SAM3 video track (e.g. 'person', which finds everyone), outputs only the tracked object that "
                        "overlaps the reference mask most over the clip: the new person in the render, picked by where the "
                        "original person was. Unlike merging all objects, people touching them stay separate.",
            inputs=[
                io.Custom("SAM3_TRACK_DATA").Input("track_data", tooltip="From SAM3 Video Track on the render."),
                io.Mask.Input("reference", tooltip="Where the person should be (the original person's mask)."),
                io.Int.Input("grow_reference", default=24, min=0, max=256,
                             tooltip="Pixels the reference is grown before measuring overlap."),
            ],
            outputs=[io.Mask.Output(display_name="mask", tooltip="The picked object, per frame."),
                     io.Mask.Output(display_name="others", tooltip="Everyone else the track found.")],
        )

    @classmethod
    def execute(cls, track_data, reference, grow_reference=24) -> io.NodeOutput:
        from comfy.ldm.sam3.tracker import unpack_masks
        packed = track_data["packed_masks"]
        H, W = track_data["orig_size"]
        if packed is None:
            z = torch.zeros(track_data["n_frames"], H, W)
            return io.NodeOutput(z, z.clone(), ui=ui.PreviewText("no objects tracked"))
        n, n_obj = packed.shape[0], packed.shape[1]
        objs = [unpack_masks(packed[:, i]).float() for i in range(n_obj)]  # each [N, Hm, Wm]
        hm, wm = objs[0].shape[1:]
        reference = _frames(reference, n, "Pick Tracked Person", "reference")
        ref = _mask_resize(reference.float(), hm, wm)
        ref = (_dilate((ref > 0.5).float(), max(0, round(grow_reference * hm / H))) > 0).float()
        scores = [float((o[:len(ref)] * ref[:len(o)]).sum()) for o in objs]
        best = max(range(n_obj), key=lambda i: scores[i])
        if scores[best] <= 0:
            raise ValueError("Pick Tracked Person: none of the %d tracked objects touches the reference mask%s, so "
                             "there is no one to pick. Check that the reference mask isn't empty (its SAM3 prompt "
                             "found the person) and that it comes from the same shot, at the same position."
                             % (n_obj, " (it is empty)" if not bool(ref.any()) else ""))
        out = F.interpolate(objs[best][:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        rest = [o for i, o in enumerate(objs) if i != best]
        others = torch.stack(rest).amax(0) if rest else torch.zeros_like(objs[best])
        others = F.interpolate(others[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        total = sum(scores) or 1.0
        info = "%d objects tracked; picked #%d (%.0f%% of the overlap with the reference)" % (n_obj, best, 100 * scores[best] / total)
        return io.NodeOutput(out, others, ui=ui.PreviewText(info))


class DetailStrengthMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompDetailStrengthMask",
            display_name="FilmComp: Detail Strength Mask",
            search_aliases=["filmcomp", "strength mask", "denoise mask", "face mask", "refine mask"],
            category=CATEGORY,
            description="Builds the per-region refine strength for MiniMax H3 Pro's Frames to AV Latent: the head refined at full "
                        "strength, the mouth at a lower strength (so it stays in sync with the original performance "
                        "while the face is rebuilt around it), everything else untouched.",
            inputs=[
                io.Mask.Input("head", tooltip="Head mask at the crop's size (SAM3 'head' on the crop)."),
                io.Mask.Input("mouth", optional=True, tooltip="Mouth mask at the crop's size (SAM3 'mouth' on the crop)."),
                io.Float.Input("head_strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Strength over the head (1 = fully regenerated)."),
                io.Float.Input("mouth_strength", default=0.35, min=0.0, max=1.0, step=0.05,
                               tooltip="0 keeps the mouth exactly as rendered; 1 refines it like the rest of the face."),
                io.Float.Input("grow", default=0.08, min=0.0, max=0.5, step=0.01,
                               tooltip="Head mask growth as a fraction of the crop's short side (hair, ears, beard)."),
                io.Float.Input("mouth_grow", default=0.03, min=0.0, max=0.3, step=0.01,
                               tooltip="Mouth mask growth as a fraction of the crop's short side (lips, chin motion)."),
                io.Combo.Input("region", options=["head", "eyes band"], default="head", optional=True,
                               tooltip="eyes band: refine only a horizontal band of the head across the eyes and "
                                       "glasses (below the brows to below the frames), at head_strength; the rest stays "
                                       "as rendered. For fixing glasses or eyes without touching the mouth and brows."),
            ],
            outputs=[io.Mask.Output(display_name="strength", tooltip="Per-pixel refine strength (0 keeps, 1 regenerates).")],
        )

    @classmethod
    def execute(cls, head, head_strength, mouth_strength, grow, mouth_grow, mouth=None, region="head") -> io.NodeOutput:
        dev = comfy.model_management.get_torch_device()
        n, h, w = head.shape
        mouth = _frames(mouth, n, "Detail Strength Mask", "mouth")
        short = min(h, w)
        out = torch.empty((n, h, w))
        for s in range(0, n, BATCH):
            e = min(n, s + BATCH)
            hm = (_dilate((head[s:e].to(dev) > 0.5).float(), int(round(grow * short))) > 0).float() * head_strength
            if region == "eyes band":
                hm = hm * _eyes_band((head[s:e].to(dev) > 0.5).float())
                out[s:e] = _blur(hm[:, None], 0.02 * short)[:, 0].clamp(0, 1).cpu()
                continue
            if mouth is not None:
                mm = (_mask_resize(mouth[s:e].float(), h, w).to(dev) > 0.5).float()
                mm = _mouth_in_head(mm, (head[s:e].to(dev) > 0.5).float())
                mm = (_dilate(mm, int(round(mouth_grow * short))) > 0).float()
                hm = torch.where(mm > 0, torch.minimum(hm, torch.full_like(hm, mouth_strength)), hm)
            out[s:e] = hm.cpu()
        return io.NodeOutput(out)


NODES = [PickTrackedPerson, DetailStrengthMask]
