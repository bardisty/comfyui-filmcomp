"""Mattes: pick the tracked person, check whether a mask is present, strength masks for region refines."""
import math

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .ops import REPORTING, _Progress, _blur, _check_cancel, _dilate, _frames, _longer, _mask_resize, _spans

CATEGORY = "FilmComp/Matte"


def _mouth_in_head(mouth, head):
    """SAM3's 'mouth' sometimes lands on the glasses or eyes. Keep only mouth pixels in the lower part of each frame's
    head (below 55% of its height, within the middle 70% of its width); if none are left, use an ellipse where a mouth
    sits in that head. mouth, head [B, H, W] 0/1 -> [B, H, W]."""
    b, h, w = mouth.shape
    out = torch.zeros_like(mouth)
    fg = head > 0
    # Transfer 1D projections for the whole batch in one sync instead of syncing multiple times per frame.
    row_any = fg.any(2).cpu().numpy()
    col_cnt = fg.sum(1).cpu().numpy()
    yy = torch.arange(h, device=mouth.device, dtype=torch.float32)[:, None]
    xx = torch.arange(w, device=mouth.device, dtype=torch.float32)[None]
    boxes = [None] * b
    zones = torch.zeros_like(mouth)
    for i in range(b):
        total = int(col_cnt[i].sum())
        if total < 50:
            out[i] = mouth[i]
            continue
        ys = np.flatnonzero(row_any[i])
        y0, y1 = float(ys[0]), float(ys[-1])
        cdf = np.cumsum(col_cnt[i])
        q_lo = 0.02 * (total - 1)
        q_hi = 0.98 * (total - 1)
        i_lo = int(np.searchsorted(cdf, q_lo + 1.0, side="left"))
        i_hi = int(np.searchsorted(cdf, q_hi + 1.0, side="left"))
        x0, x1 = float(min(i_lo, w - 1)), float(min(i_hi, w - 1))
        boxes[i] = (y0, y1, x0, x1)
        hh, ww = y1 - y0, x1 - x0
        zones[i] = ((yy >= y0 + 0.55 * hh) & (yy <= y1) & (xx >= x0 + 0.15 * ww) & (xx <= x1 - 0.15 * ww)).float()
    masked = mouth * zones
    m_sums = masked.sum(dim=(1, 2)).cpu().tolist()
    for i in range(b):
        box = boxes[i]
        if box is None:
            continue
        y0, y1, x0, x1 = box
        hh, ww = y1 - y0, x1 - x0
        if m_sums[i] < 0.002 * hh * ww:
            cy, cx = y0 + 0.76 * hh, (x0 + x1) / 2
            out[i] = ((((yy - cy) / (0.09 * hh)) ** 2 + ((xx - cx) / (0.2 * ww)) ** 2) <= 1).float()
        else:
            out[i] = masked[i]
    return out


def _eyes_band(head):
    """Rows of each frame's head across the eyes and glasses: 37% to 62% of the head's height from its top (hair
    included), full width. head [B, H, W] 0/1 -> [B, H, W] 0/1."""
    out = torch.zeros_like(head)
    row_any = (head.amax(2) > 0).cpu().numpy()
    for i in range(head.shape[0]):
        ys = np.flatnonzero(row_any[i])
        if len(ys) < 10:
            continue
        y0, y1 = int(ys[0]), int(ys[-1])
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
        longer = _longer(n, reference=reference)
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
        return io.NodeOutput(out, others, ui=ui.PreviewText("\n".join([info, *longer])))


def _temporal_median_binary(mask, window):
    """Odd-window temporal median of a [N, H, W] binary (0/1) mask, edge-padded. Removes isolated dropouts or spikes
    up to (window - 1) // 2 frames long without lagging smooth motion."""
    n = mask.shape[0]
    if window <= 1 or n < 3:
        return mask
    k = min(window | 1, n if n % 2 == 1 else n - 1)
    if k < 3:
        return mask
    r = k // 2
    thresh = (k + 1) // 2
    b = (mask > 0.5).to(torch.int16)
    out = torch.empty_like(mask)
    acc = b[0] * (r + 1)
    for j in range(1, r + 1):
        acc = acc + b[min(n - 1, j)]
    out[0] = (acc >= thresh).to(mask.dtype)
    for t in range(1, n):
        acc = acc - b[max(0, t - 1 - r)] + b[min(n - 1, t + r)]
        out[t] = (acc >= thresh).to(mask.dtype)
    return out


def _temporal_gaussian(mask, sigma):
    """1D Gaussian smoothing along frame dim 0 of [N, H, W], edge-padded."""
    n = mask.shape[0]
    if sigma <= 0 or n < 2:
        return mask
    r = max(1, int(math.ceil(sigma * 3)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    w = torch.exp(-(t * t) / (2 * sigma * sigma))
    w = (w / w.sum()).tolist()
    out = torch.zeros_like(mask)
    for off, wi in zip(range(-r, r + 1), w):
        if off == 0:
            out.add_(mask, alpha=wi)
        elif off > 0:
            k = min(off, n)
            if n > k:
                out[:-k].add_(mask[k:], alpha=wi)
            out[n - k:].add_(mask[-1:], alpha=wi)
        else:
            k = min(-off, n)
            if n > k:
                out[k:].add_(mask[:-k], alpha=wi)
            out[:k].add_(mask[:1], alpha=wi)
    return out.clamp(0, 1)


def _temporal_on_dev(fn, mask, arg, dev):
    """Run a frame-axis temporal helper on dev in spatial row strips (capped to ~64 MB) when dev is a GPU."""
    tdev = torch.device(dev)
    if tdev.type == "cpu" or mask.device == tdev:
        return fn(mask, arg)
    n, h, w = mask.shape
    rows = max(16, min(h, (64 << 20) // max(1, n * w * 4)))
    if rows >= h:
        return fn(mask.to(tdev), arg).cpu()
    out = torch.empty_like(mask)
    for r0 in range(0, h, rows):
        _check_cancel()
        r1 = min(h, r0 + rows)
        out[:, r0:r1] = fn(mask[:, r0:r1].to(tdev), arg).cpu()
    return out


def _detail_strength_mask(head, head_strength, mouth_strength, grow, mouth_grow, mouth=None, region="head",
                          temporal_smooth=0, dev="cpu"):
    """Build per-frame refine/blend strength mask from head (and optional mouth) masks. Pure tensor helper."""
    n, h, w = head.shape
    mouth = _frames(mouth, n, "Detail Strength Mask", "mouth")
    head_bin = (head > 0.5).float()
    if temporal_smooth > 1 and n >= 3:
        head_bin = _temporal_on_dev(_temporal_median_binary, head_bin, temporal_smooth, dev)
    mouth_bin = None
    if mouth is not None:
        mouth_bin = (_mask_resize(mouth.float(), h, w) > 0.5).float()
        if temporal_smooth > 1 and n >= 3:
            mouth_bin = _temporal_on_dev(_temporal_median_binary, mouth_bin, temporal_smooth, dev)
    short = min(h, w)
    out = torch.empty((n, h, w))
    for s, e in _spans(n, _Progress(n)):
        hb = head_bin[s:e].to(dev)
        hm = (_dilate(hb, int(round(grow * short))) > 0).float() * head_strength
        if region == "eyes band":
            hm = hm * _eyes_band(hb)
            out[s:e] = _blur(hm[:, None], 0.02 * short)[:, 0].clamp(0, 1).cpu()
            continue
        if mouth_bin is not None:
            mm = _mouth_in_head(mouth_bin[s:e].to(dev), hb)
            mm = (_dilate(mm, int(round(mouth_grow * short))) > 0).float()
            hm = torch.where(mm > 0, torch.minimum(hm, torch.full_like(hm, mouth_strength)), hm)
        out[s:e] = hm.cpu()
    if temporal_smooth > 1 and n >= 3:
        out = _temporal_on_dev(_temporal_gaussian, out, temporal_smooth / 5.0, dev)
    return out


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
                io.Mask.Input("head", tooltip="Head or face mask at the crop's size (SAM3 'head' or 'face' on the crop)."),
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
                io.Int.Input("temporal_smooth", default=0, min=0, max=15, optional=True,
                             tooltip="Frame window for temporal smoothing (0 = off, 5 = 5-frame median + soft temporal "
                                     "feather). Removes isolated single- or two-frame SAM 3 dropouts (ears on profile "
                                     "turns, passing snow or hands) and softens mask entry/exit."),
            ],
            outputs=[io.Mask.Output(display_name="strength", tooltip="Per-pixel refine strength (0 keeps, 1 regenerates).")],
        )

    @classmethod
    def execute(cls, head, head_strength, mouth_strength, grow, mouth_grow, mouth=None, region="head",
                temporal_smooth=0) -> io.NodeOutput:
        dev = comfy.model_management.get_torch_device()
        out = _detail_strength_mask(head, head_strength, mouth_strength, grow, mouth_grow, mouth=mouth,
                                    region=region, temporal_smooth=temporal_smooth, dev=dev)
        return io.NodeOutput(out)


def _mask_present(mask, min_size=0.04, min_frames=1, threshold=0.5):
    """Whether a [N, H, W] (or [H, W]) mask covers at least min_size of the frame's short side in at least min_frames
    frames. Returns (found, count, info)."""
    if mask.ndim == 2:
        mask = mask[None]
    n, H, W = mask.shape
    if n == 0 or H == 0 or W == 0:
        return False, 0, "not found: mask is empty"
    short = min(H, W)
    min_px = min_size * short
    min_area = 0.25 * min_px * min_px
    present_any = 0
    matched = []
    largest = (0, 0)
    largest_area = 0
    largest_rank = (-1.0, -1)
    for s, e in _spans(n):
        fg = mask[s:e] > threshold
        areas = fg.flatten(1).sum(dim=1)
        for idx in torch.nonzero(areas > 0, as_tuple=False).flatten().tolist():
            present_any += 1
            area = int(areas[idx])
            frame = fg[idx]
            ys = torch.nonzero(frame.any(dim=1), as_tuple=False)
            xs = torch.nonzero(frame.any(dim=0), as_tuple=False)
            bh = int(ys[-1] - ys[0]) + 1
            bw = int(xs[-1] - xs[0]) + 1
            rank = (float(min(bw, bh)) if area >= min_area else math.sqrt(area), area)
            if rank > largest_rank:
                largest_rank = rank
                largest, largest_area = (bw, bh), area
            if min_px <= 0 or (min(bw, bh) >= min_px and area >= min_area):
                matched.append((bw, bh))
    count = len(matched)
    found = count >= min_frames
    unit = "frame" if n == 1 else "frames"
    if found:
        ws = sorted(b[0] for b in matched)
        hs = sorted(b[1] for b in matched)
        mw, mh = ws[count // 2], hs[count // 2]
        pct = 100.0 * min(mw, mh) / short
        info = "found in %d/%d %s (median %dx%d px, %.0f%% of short side)" % (count, n, unit, mw, mh, pct)
    elif present_any == 0:
        info = "not found: mask is empty" if n == 1 else "not found: mask is empty in all %d frames" % n
    elif count == 0:
        if min(largest) < min_px:
            info = "not found: mask in %d/%d %s, largest %dx%d px (below %.0f px min_size)" % (
                present_any, n, unit, largest[0], largest[1], min_px)
        else:
            info = "not found: mask in %d/%d %s, too sparse (%d px area, need %.0f)" % (
                present_any, n, unit, largest_area, min_area)
    else:
        info = "not found: met min_size in %d/%d %s (need %d)" % (count, n, unit, min_frames)
    return found, count, info


class MaskPresent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompMaskPresent",
            display_name="FilmComp: Mask Present",
            search_aliases=["filmcomp", "has mask", "mask empty", "mask check", "person check", "matte", "switch"],
            category=CATEGORY,
            **REPORTING,
            description="Checks whether a mask (from SAM 3, say) covers anything big enough to work on. Wire found to an "
                        "If/Else Switch so a person or head pass skips quietly when the shot has nobody (or only a "
                        "speck) instead of failing Person Crop.",
            inputs=[
                io.Mask.Input("mask", tooltip="Single mask or per-frame masks, e.g. from SAM3 Track to Mask."),
                io.Float.Input("min_size", default=0.04, min=0.0, max=1.0, step=0.01,
                               tooltip="Minimum box short side as a fraction of the frame's short side (0.04 is about "
                                       "46 px at 1152p, or 92 px at 4K). Masks smaller than this count as absent, "
                                       "skipping specks and distant figures too small to refine. 0 accepts any "
                                       "non-empty mask."),
                io.Int.Input("min_frames", default=1, min=1, max=10000,
                             tooltip="At least this many frames must have a mask meeting min_size."),
                io.Float.Input("threshold", default=0.5, min=0.01, max=1.0, step=0.01, advanced=True,
                               tooltip="Mask value that counts as foreground (matches Person Crop's 0.5)."),
            ],
            outputs=[
                io.Boolean.Output(display_name="found", tooltip="True when at least min_frames frames meet min_size."),
                io.Int.Output(display_name="frames", tooltip="Number of frames where the mask met min_size."),
            ],
        )

    @classmethod
    def execute(cls, mask, min_size=0.04, min_frames=1, threshold=0.5) -> io.NodeOutput:
        found, count, info = _mask_present(mask, min_size=min_size, min_frames=min_frames, threshold=threshold)
        return io.NodeOutput(found, count, ui=ui.PreviewText(info))


NODES = [PickTrackedPerson, DetailStrengthMask, MaskPresent]
