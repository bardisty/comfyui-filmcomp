"""Crops around a person or a box, scaled to a model's canvas, and pasting them back."""
import json
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .camera import _frame_list
from .ops import (REPORTING, STRETCH, _Progress, _blur, _dilate, _frames, _longer, _mask_resize, _resize, _spans, _stretch,
                  _track_one_object)

CATEGORY = "FilmComp/Crop"


FOCUS = {"upper body": 0.55, "head and shoulders": 0.32, "full person": 1.0}


# Frame-count rules of video models, as (step, first): lengths first, first + step, ... These labels are stored in
# saved workflows: never rename them.
FRAME_GRIDS = {"MiniMax H3 (17k+5)": (17, 5), "VOID (8k-3)": (8, 5), "Wan / Hunyuan (4k+1)": (4, 1),
               "LTX (8k+1)": (8, 1), "none": (1, 1)}
H3_GRID, VOID_GRID = "MiniMax H3 (17k+5)", "VOID (8k-3)"


def _pad_length(n, grid):
    """Next frame count at or above n on a (step, first) grid."""
    step, first = grid
    return max(first, n + (first - n) % step)


def _grid_length(n):
    """Next H3 frame count (17k+5) at or above n."""
    return _pad_length(n, FRAME_GRIDS[H3_GRID])


def _grid_input(default):
    return io.Combo.Input("frame_grid", options=list(FRAME_GRIDS), default=default, optional=True,
                          tooltip="The video model's frame-count rule: the clip is padded to the next valid length "
                                  "by repeating the last frame. Paste Crop drops the padding again.")


def _padded(n, length, label):
    return "%d frames, %d padded for %s" % (n, length - n, label) if label != "none" else "%d frames" % n


def _canvas_for(w, h, short_edge=768):
    """Canvas for a w x h box: short edge `short_edge`, area capped at short_edge^2 * 1.75 (1344/768), sides multiples
    of 32. A box wider than 1.75:1, 16:9 included, can get a shorter short edge to stay under the cap: 16:9 keeps it
    at 384, 480 and 768 but gets 1184x672 at 704. A 16:9 box gets H3's 1344x768 at 768, VOID's 672x384 at 384 and
    Wan's 832x480 at 480. No setting gives Wan's 1280x720 (720 isn't a multiple of 32; 736 gives 1248x704). 32 px
    sides also suit models on a 16 px grid (Wan) or a 32 px grid (LTX)."""
    ratio = w / h
    nw, nh = (short_edge * ratio, short_edge) if ratio >= 1 else (short_edge, short_edge / ratio)
    cap = short_edge * short_edge * 1344 / 768
    if nw * nh > cap:
        s = math.sqrt(cap / (nw * nh))
        nw, nh = nw * s, nh * s
    cw, ch = max(32, round(nw / 32) * 32), max(32, round(nh / 32) * 32)
    if cw * ch <= cap:
        return cw, ch

    # Rounding (including the 32 px minimum) can put us back over budget.
    # Try the rounded short side and one grid step down. Fit the long side
    # to the source aspect at each size, preferring more pixels on ties.
    aspect = max(w, h) / min(w, h)
    short = min(cw, ch)
    candidates = []
    for side in (short, short - 32):
        if side < 32:
            continue
        limit = int(cap // (side * 32)) * 32
        long_side = min(round(side * aspect / 32) * 32, limit)
        candidates.append((long_side, side))
    width, height = min(candidates, key=lambda size: (abs(size[0] / size[1] - aspect), -size[0] * size[1]))
    return (width, height) if w >= h else (height, width)


def _stretched(bw, bh, cw, ch, advice):
    """A warning when the crop is out of shape, or nothing. Paste Crop undoes it, but the model works on a picture that
    is too wide or too tall."""
    if _stretch(bw, bh, cw, ch) <= STRETCH:
        return ""
    return ("WARNING: the crop is stretched. The %dx%d box is scaled %.2fx across and %.2fx down to the %dx%d canvas. "
            "%s\n" % (bw, bh, cw / bw, ch / bh, cw, ch, advice))


AT_THE_EDGE = "The box reached the edge of the frame. Try a smaller margin or another short_edge."


def _parse_box(box, node):
    """A box string from Person Crop, Inpaint Crop or Crop a Fixed Box -> dict, with a readable error otherwise."""
    def whole(v, low=None):  # JSON true and false load as bool, which is an int to isinstance
        return isinstance(v, int) and not isinstance(v, bool) and (low is None or v >= low)

    try:
        b = json.loads(box)
        if not (isinstance(b, dict) and whole(b.get("w"), 1) and whole(b.get("h"), 1) and b.get("xy")
                and isinstance(b["xy"], list) and all(isinstance(p, list) and len(p) == 2 and all(map(whole, p))
                                                      for p in b["xy"])
                and ("W" in b) == ("H" in b) and all(whole(b[k], 1) for k in ("W", "H") if k in b)):
            raise ValueError
        grid = b.get("grid", FRAME_GRIDS[H3_GRID])  # boxes saved before they stored a grid were padded for H3
        if not (isinstance(grid, list | tuple) and len(grid) == 2 and all(whole(v, 1) for v in grid)):
            raise ValueError
        b["grid"] = tuple(grid)
    except (ValueError, TypeError):
        raise ValueError("%s: the box input must come from Person Crop, Inpaint Crop or Crop a Fixed Box, "
                         "got %r" % (node, str(box)[:80])) from None
    return b


def _check_size(node, name, images, W, H, ref):
    if (images.shape[2], images.shape[1]) != (W, H):
        raise ValueError("%s: %s are %dx%d, but %s are %dx%d. Connect inputs from the same shot (on a stabilized "
                         "canvas, all of them on the canvas)." % (node, name, images.shape[2], images.shape[1],
                                                                  ref, W, H))


def _crop_boxes(m, focus, margin, short_edge, follow, canvas=None, empty="the mask is empty in every frame",
                size_quantile=0.9):
    """One box size for the whole shot around the (focused part of the) masked object, per-frame position (smoothed
    when following), and the canvas it scales to. When following, the size is the size_quantile of the per-frame boxes
    (0.9: a frame where the mask briefly grows doesn't blow up the whole crop). m [n, H, W] -> (bw, bh, cw, ch, xy,
    boxes)."""
    canvas = canvas or _canvas_for
    n, H, W = m.shape
    boxes = []
    for t in range(n):
        fg = m[t] > 0
        row_any = fg.any(1)
        if not bool(row_any.any()):
            boxes.append(None)
            continue
        ys = torch.nonzero(row_any, as_tuple=False)
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        y1 = y0 + max(16, int(round((y1 - y0) * FOCUS[focus])))
        cols = torch.nonzero(fg[y0:y1].any(0), as_tuple=False)
        boxes.append((int(cols[0]), int(cols[-1]) + 1, y0, y1))
    known = [b for b in boxes if b is not None]
    if not known:
        raise ValueError(empty)
    for t in range(n):  # frames without the person borrow the nearest known box
        if boxes[t] is None:
            boxes[t] = min(((abs(u - t), boxes[u]) for u in range(n) if boxes[u] is not None))[1]
    bt = torch.tensor(boxes, dtype=torch.float32)  # [n, 4] x0 x1 y0 y1
    if follow:
        bw = float(torch.quantile(bt[:, 1] - bt[:, 0], size_quantile)) * (1 + margin)
        bh = float(torch.quantile(bt[:, 3] - bt[:, 2], size_quantile)) * (1 + margin)
        cx, cy = (bt[:, 0] + bt[:, 1]) / 2, (bt[:, 2] + bt[:, 3]) / 2
        r = 12
        k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * 5.0 ** 2))
        k = (k / k.sum()).view(1, 1, -1)
        smooth = lambda v: F.conv1d(F.pad(v.view(1, 1, -1), (r, r), mode="replicate"), k).view(-1)
        cx, cy = smooth(cx), smooth(cy)
    else:
        x0, x1 = float(bt[:, 0].min()), float(bt[:, 1].max())
        y0, y1 = float(bt[:, 2].min()), float(bt[:, 3].max())
        bw, bh = (x1 - x0) * (1 + margin), (y1 - y0) * (1 + margin)
        cx, cy = torch.full((n,), (x0 + x1) / 2), torch.full((n,), (y0 + y1) / 2)
    cw, ch = canvas(bw, bh, short_edge)
    if bw / bh < cw / ch:
        bw = bh * cw / ch
    else:
        bh = bw * ch / cw
    bw, bh = int(round(min(bw, W))), int(round(min(bh, H)))
    cw, ch = canvas(bw, bh, short_edge)
    xy = []
    for t in range(n):
        x = float(cx[t]) - bw / 2
        y = float(cy[t]) - bh / 2
        # keep the tracked object wholly inside the box (when it fits), so the paste edge never crosses it
        ox0, ox1, oy0, oy1 = boxes[t]
        if ox1 - ox0 <= bw:
            x = min(max(x, ox1 - bw), ox0)
        if oy1 - oy0 <= bh:
            y = min(max(y, oy1 - bh), oy0)
        xy.append((int(round(min(max(x, 0), W - bw))), int(round(min(max(y, 0), H - bh)))))
    return bw, bh, cw, ch, xy, boxes


def _focus_pieces(m, focus):
    """[n, H, W] bool masks -> each connected piece cut to its own top `focus` share, so a box around the union holds
    the focused part of every piece (focus on the union would cut off a piece that sits lower than the others)."""
    import cv2
    import numpy as np
    out = torch.zeros_like(m)
    for t in range(m.shape[0]):
        k, lab, stats = cv2.connectedComponentsWithStats(m[t].numpy().astype(np.uint8), connectivity=8)[:3]
        if k > 1:
            top, h = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_HEIGHT]
            cut = top + np.maximum(1, np.round(h * FOCUS[focus])).astype(np.int64)
            keep = (lab > 0) & (np.arange(lab.shape[0])[:, None] < cut[lab])
            out[t] = torch.from_numpy(keep)
    return out


def _void_length(n):
    """VOID (CogVideoX-Fun V1.5) needs an even number of latent frames: n padded up to 8j-3 (5, 13, 21, ...)."""
    return _pad_length(n, FRAME_GRIDS[VOID_GRID])


class PersonCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompPersonCrop",
            display_name="FilmComp: Person Crop",
            search_aliases=["filmcomp", "crop", "face crop", "head crop", "person crop", "region crop"],
            category=CATEGORY,
            **REPORTING,
            description="Finds the replaced person (where the composite differs from the original, or a given mask), takes "
                        "a box of one size around them (following them, or fixed for the shot), and scales it to a canvas for the video model (short_edge), so a hi-res refine "
                        "spends its pixels on the person instead of the whole frame. Pads the frame count to the video "
                        "model's rule (frame_grid).",
            inputs=[
                io.Image.Input("frames", tooltip="The composite (person already replaced)."),
                io.Image.Input("original", optional=True, tooltip="The untouched footage; the difference finds the person."),
                io.Mask.Input("mask", optional=True, tooltip="Person mask (e.g. SAM3). With the original too, only the parts that "
                              "changed are kept, so other people the detector finds are ignored."),
                io.Combo.Input("focus", options=list(FOCUS), default="upper body",
                               tooltip="Part of the person the box covers: the head and torso give a wide shot's small face "
                                       "far more pixels than the whole body can."),
                io.Float.Input("margin", default=0.25, min=0.0, max=2.0, step=0.05,
                               tooltip="Extra box size around the person, as a fraction of the box."),
                io.Int.Input("short_edge", default=768, min=256, max=1536, step=32,
                             tooltip="Canvas short edge. Sides are multiples of 32 and the area is at most 1.75x "
                                     "the short edge squared: a 16:9 box gets 1344x768 at 768 (H3's size) or "
                                     "832x480 at 480 (Wan's)."),
                io.Boolean.Input("follow", default=True,
                                 tooltip="Move the box with the person (fixed size, smoothed center) instead of one box "
                                         "covering everywhere they go: much tighter when they move around."),
                io.Boolean.Input("single_object", default=True,
                                 tooltip="Follow one object only: each frame keeps the mask piece that continues the "
                                         "previous frame's (the detector may also pick up e.g. a bottle raised to the "
                                         "face, which would drag the box off the head)."),
                io.Float.Input("threshold", default=0.06, min=0.01, max=0.5, step=0.01, advanced=True,
                               tooltip="Difference (0-1) that counts as changed, after a light blur."),
                _grid_input(H3_GRID),
            ],
            outputs=[io.Image.Output(display_name="crop", tooltip="The crop at the canvas size, padded for the model."),
                     io.Mask.Output(display_name="mask", tooltip="The person in the frames (not in the crop), "
                                                                 "limited to the box."),
                     io.String.Output(display_name="box", tooltip="Where the crop came from, for Paste Crop and Crop With Box."),
                     io.Int.Output(display_name="width", tooltip="Canvas width of the crop, for the model."),
                     io.Int.Output(display_name="height", tooltip="Canvas height of the crop, for the model."),
                     io.Int.Output(display_name="length", tooltip="Frame count padded for the model; Paste Crop drops the padding.")],
        )

    @classmethod
    def execute(cls, frames, focus, margin, short_edge, follow=True, single_object=True, threshold=0.06, original=None,
                mask=None, frame_grid=H3_GRID) -> io.NodeOutput:
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        dev = comfy.model_management.get_torch_device()
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Person Crop", "mask")
        progress = _Progress(((original is not None) + single_object + 1) * n)
        if original is not None:
            _check_size("Person Crop", "the original frames", original, W, H, "the composite frames")
            if original.shape[0] < n:
                raise ValueError("Person Crop: the original has %d frames and the composite %d. Connect the same "
                                 "shot to both." % (original.shape[0], n))
        if mask is not None and original is not None:
            # a detector mask (may include other people) kept only where the frame actually changed
            mk = (_mask_resize(mask[:n].float(), H, W) > 0.5).float()
            m = torch.empty((n, H, W))
            for s, e in _spans(n, progress):
                d = (frames[s:e, ..., :3].to(dev) - original[s:e, ..., :3].to(dev)).abs().mean(-1, keepdim=True)
                d = (_blur(d.movedim(-1, 1), 2.0)[:, 0] > threshold).float()
                d = -F.max_pool2d(-d[:, None], 5, stride=1, padding=2)[:, 0]
                m[s:e] = mk[s:e] * (_dilate(d, 24).cpu() > 0).float()
        elif mask is not None:
            m = (_mask_resize(mask[:n].float(), H, W) > 0.5).float()
        elif original is not None:
            m = torch.empty((n, H, W))
            for s, e in _spans(n, progress):
                d = (frames[s:e, ..., :3].to(dev) - original[s:e, ..., :3].to(dev)).abs().mean(-1, keepdim=True)
                d = _blur(d.movedim(-1, 1), 2.0)[:, 0]
                d = (d > threshold).float()
                d = -F.max_pool2d(-d[:, None], 5, stride=1, padding=2)[:, 0]  # erode specks (compression, grain)
                m[s:e] = _dilate(d, 6).cpu()
        else:
            raise ValueError("Person Crop needs the original footage or a mask")
        if single_object:
            m = _track_one_object(m, progress)
        if mask is not None and original is not None:
            empty = ("Person Crop: no part of the mask changed between the original and the composite. Check that "
                     "the mask covers the replaced person, or lower threshold.")
        elif mask is not None:
            empty = "Person Crop: the mask is empty in every frame."
        else:
            empty = ("Person Crop: the composite doesn't differ from the original anywhere. Connect the composite "
                     "to frames and the untouched footage to original, or lower threshold.")
        bw, bh, cw, ch, xy, boxes = _crop_boxes(m, focus, margin, short_edge, follow, empty=empty)
        length = _pad_length(n, FRAME_GRIDS[frame_grid])
        crop = torch.empty((n, ch, cw, 3), dtype=frames.dtype)
        inset = max(4, min(bw, bh) // 16)
        for s, e in _spans(n, progress):
            patches = torch.stack([frames[t, by:by + bh, bx:bx + bw, :3] for t, (bx, by) in enumerate(xy[s:e], s)])
            crop[s:e] = _resize(patches.to(dev).float(), ch, cw).to(crop.device, crop.dtype)
            for t, (bx, by) in enumerate(xy[s:e], s):
                # only the boxed part of the person is refined: limit the mask to the box, inset so a feathered edge
                # stays inside it
                ry0, ry1 = by + (inset if by > 0 else 0), by + bh - (inset if by + bh < H else 0)
                rx0, rx1 = bx + (inset if bx > 0 else 0), bx + bw - (inset if bx + bw < W else 0)
                if ry0 > 0:
                    m[t, :ry0] = 0
                if ry1 < H:
                    m[t, ry1:] = 0
                if rx0 > 0:
                    m[t, ry0:ry1, :rx0] = 0
                if rx1 < W:
                    m[t, ry0:ry1, rx1:] = 0
        if length > n:
            crop = torch.cat([crop, crop[-1:].repeat(length - n, 1, 1, 1)], dim=0)
        box = json.dumps({"w": bw, "h": bh, "xy": xy, "W": W, "H": H, "grid": FRAME_GRIDS[frame_grid]})
        info = "%s box %dx%d -> canvas %dx%d (%.2fx), %s" % (
            "moving" if follow else "fixed", bw, bh, cw, ch, cw / bw, _padded(n, length, frame_grid))
        info = _stretched(bw, bh, cw, ch, AT_THE_EDGE) + "\n".join([info, *longer])
        if cw / bw > 6 or min(bw, bh) < 64:
            info = ("WARNING: the box is only %dx%d, so the crop is a %.0fx blow-up with little real detail. Check that "
                    "the mask covers the person%s.\n" % (bw, bh, cw / bw, ", and lower threshold if it is set too "
                    "high" if original is not None else "")) + info
        return io.NodeOutput(crop, m, box, cw, ch, length, ui=ui.PreviewText(info))


class PasteCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompPasteCrop",
            display_name="FilmComp: Paste Crop",
            search_aliases=["filmcomp", "paste", "uncrop", "stitch crop", "paste back"],
            category=CATEGORY,
            **REPORTING,
            description="Scales a crop back to its box (from Person Crop, Inpaint Crop or Crop a Fixed Box) and pastes "
                        "the whole box into the frames, dropping the frame padding. To keep only part of the box, "
                        "connect a mask in crop space (e.g. the refine strength): it comes out in frame space, for "
                        "Image Composite Masked or Replacement Composite to blend with.",
            inputs=[io.Image.Input("frames", tooltip="The frames the box was cut from (on a stabilized canvas, the "
                                                     "canvas)."),
                    io.Image.Input("crop", tooltip="The processed crop, at any size; padding frames are dropped."),
                    io.String.Input("box", force_input=True, tooltip="The box output of the crop node."),
                    io.Mask.Input("mask", optional=True,
                                  tooltip="A mask at the crop's size (one or one per frame). It doesn't limit the "
                                          "paste: it is put back in frame space as the mask output, zero outside "
                                          "the box, to blend the paste with.")],
            outputs=[io.Image.Output(display_name="frames", tooltip="The frames with the crop pasted back."),
                     io.Mask.Output(display_name="mask", tooltip="The mask input put back in the frames, zero outside "
                                                                 "the box.")],
        )

    @classmethod
    def execute(cls, frames, crop, box, mask=None) -> io.NodeOutput:
        b = _parse_box(box, "Paste Crop")
        bw, bh, xy = b["w"], b["h"], b["xy"]
        n = len(xy)
        longer = _longer(crop.shape[0], mask=mask)
        mask = _frames(mask, n, "Paste Crop", "mask")
        if "W" in b:
            _check_size("Paste Crop", "the frames", frames, b["W"], b["H"], "the frames the box was cut from")
        if frames.shape[0] < n:
            raise ValueError("Paste Crop: the box covers %d frames but frames has %d. Connect the frames the box was "
                             "cut from." % (n, frames.shape[0]))
        if crop.shape[0] < n:
            raise ValueError("Paste Crop: the crop has %d frames but the box covers %d. Set the model's frame count to "
                             "the crop node's length. If the model can't make that many, choose its own rule in the crop "
                             "node's frame_grid. That is set to %s now."
                             % (crop.shape[0], n, next((k for k, v in FRAME_GRIDS.items() if v == b["grid"]), "none")))
        if mask is not None and tuple(mask.shape[1:]) == tuple(frames.shape[1:3]) != tuple(crop.shape[1:3]):
            raise ValueError("Paste Crop: the mask is the size of the frames (%dx%d), but it must be in crop space "
                             "(%dx%d), like a crop node's crop_mask. Person Crop's mask is in the frames already: "
                             "use it directly, without Paste Crop." % (frames.shape[2], frames.shape[1],
                                                                        crop.shape[2], crop.shape[1]))
        dev = comfy.model_management.get_torch_device()
        if not isinstance(dev, (torch.device, str)):
            dev = torch.device("cpu")
        out = frames[:n].clone()
        m_out = torch.zeros((n, frames.shape[1], frames.shape[2]))
        static_m = (mask is not None and (mask.shape[0] == 1 or mask.stride(0) == 0))
        cached_m = _mask_resize(mask[0:1].to(dev).float(), bh, bw)[0].cpu() if static_m else None
        for s, e in _spans(n, _Progress(n)):
            resized = _resize(crop[s:e, ..., :3].to(dev).float(), bh, bw).to(out.device, out.dtype)
            m_batch = (_mask_resize(mask[s:e].to(dev).float(), bh, bw).cpu()
                       if mask is not None and not static_m else None)
            for i, (bx, by) in enumerate(xy[s:e]):
                t = s + i
                out[t, by:by + bh, bx:bx + bw, :3] = resized[i]
                if mask is not None:
                    m_out[t, by:by + bh, bx:bx + bw] = cached_m if static_m else m_batch[i]
        info = "\n".join(["%d frames, a %dx%d box pasted into %dx%d" % (n, bw, bh, frames.shape[2], frames.shape[1]),
                          *longer])
        padded = _pad_length(n, b["grid"])
        if crop.shape[0] > padded:
            info = ("WARNING: the crop has %d frames, but the box covers %d%s. The rest were dropped. Check that both "
                    "come from the same shot.\n"
                    % (crop.shape[0], n, ", or %d with its padding" % padded if padded > n else "")) + info
        if frames.shape[0] > n:
            info = ("WARNING: frames has %d frames and the box covers %d, so the output ends after frame %d.\n"
                    % (frames.shape[0], n, n - 1)) + info
        return io.NodeOutput(out, m_out, ui=ui.PreviewText(info))


class CropWithBox(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompCropWithBox",
            display_name="FilmComp: Crop With Box",
            search_aliases=["filmcomp", "crop", "crop reference"],
            category=CATEGORY,
            **REPORTING,
            description="Crops images, a mask or both with a box from Person Crop, Inpaint Crop or Crop a Fixed Box, scaled "
                        "to width x height. A single frame is cropped "
                        "with the box at frame `index` (e.g. the repainted reference); a clip is cropped frame by frame, "
                        "following the box (e.g. the footage as the driving video for a head render). Works at any image "
                        "size (the box is scaled to it). A clip is padded to the frame-count rule of the node the box "
                        "came from.",
            inputs=[
                io.String.Input("box", force_input=True, tooltip="The box output of a crop node."),
                io.Int.Input("index", default=0, min=0, max=100000, tooltip="Frame of the shot a single image or mask comes from."),
                io.Int.Input("width", default=768, min=16, max=8192, force_input=True,
                             tooltip="Output width, usually the crop node's width."),
                io.Int.Input("height", default=768, min=16, max=8192, force_input=True,
                             tooltip="Output height, usually the crop node's height."),
                io.Image.Input("images", optional=True, tooltip="A single image or a clip of the same shot, at any size."),
                io.Mask.Input("mask", optional=True, tooltip="A single mask or one per frame of the same shot, at any size. "
                                                             "It works with or without images."),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The cropped images. Black without an images input."),
                     io.Mask.Output(display_name="mask", tooltip="The cropped mask. Empty without a mask input.")],
        )

    @classmethod
    def execute(cls, box, index, width, height, images=None, mask=None) -> io.NodeOutput:
        node = "Crop With Box"
        if images is None and mask is None:
            raise ValueError("Crop With Box: connect images, a mask or both.")
        b = _parse_box(box, node)
        xy = b["xy"]
        given = [len(v) for v in (images, mask) if v is not None]
        # a single frame comes from frame `index`; a clip starts where the box starts
        still = max(given) == 1
        count = len(images) if images is not None and len(images) > 1 else max(given)
        n = 1 if still else min(count, len(xy))
        length = 1 if still else _pad_length(n, b["grid"])
        progress = _Progress(n * len(given))

        def crop(batch):
            """[n, h, w, c] at any size -> [length, height, width, c], each frame with its own box position."""
            sy, sx = batch.shape[1] / b.get("H", batch.shape[1]), batch.shape[2] / b.get("W", batch.shape[2])
            out = torch.empty((length, height, width, batch.shape[3]), dtype=batch.dtype)
            for t in range(n):
                bx, by = xy[min(index, len(xy) - 1) if still else t]
                x0, y0 = int(round(bx * sx)), int(round(by * sy))
                x1, y1 = int(round((bx + b["w"]) * sx)), int(round((by + b["h"]) * sy))
                out[t] = _resize(batch[t:t + 1, y0:y1, x0:x1], height, width)[0]
                progress.update()
            out[n:] = out[n - 1]
            return out

        clip = "images" if images is not None and len(images) > 1 else "mask"    # the one that sets the length
        longer = [] if images is None or still else _longer(count, mask=mask)
        images, mask = _frames(images, n, node, "images"), _frames(mask, n, node, "mask")
        # an output whose input isn't connected costs no memory
        out = crop(images[..., :3]) if images is not None else torch.zeros((1, 1, 1, 3)).expand(length, height, width, 3)
        m_out = crop(mask[..., None])[..., 0] if mask is not None else torch.zeros((1, 1, 1)).expand(length, height, width)
        what = "image" if images is not None else "mask"
        if still:
            info = "1 %s, cropped to %dx%d with the box of frame %d" % (what, width, height, min(index, len(xy) - 1))
            if index >= len(xy) and len(set(map(tuple, xy))) > 1:    # a box that holds still is the same everywhere
                info = ("WARNING: index is %d, but the box ends at frame %d, so that frame's box was used.\n"
                        % (index, len(xy) - 1)) + info
        else:
            info = "\n".join(["%d frames, cropped to %dx%d%s"
                              % (n, width, height, ", %d padded" % (length - n) if length > n else ""), *longer])
            if count > len(xy):
                info = ("WARNING: %s has %d frames and the box covers %d, so the rest were dropped.\n"
                        % (clip, count, len(xy))) + info
        return io.NodeOutput(out, m_out, ui=ui.PreviewText(info))


class InpaintCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompInpaintCrop",
            display_name="FilmComp: Inpaint Crop (for video inpainting)",
            search_aliases=["filmcomp", "crop", "inpaint crop", "object removal", "video inpainting"],
            category=CATEGORY,
            **REPORTING,
            description="Crops the footage around a person for a video inpainting model (VOID): a box that follows them, "
                        "scaled to the model's size, plus the matching removal mask. VOID runs at about 672x384, so "
                        "cropping keeps the fill sharp instead of stretching a whole-frame fill. Paste the result back "
                        "with Paste Crop to get a clean plate; `valid` marks where it covers.",
            inputs=[
                io.Image.Input("frames", tooltip="The source footage."),
                io.Mask.Input("mask", tooltip="The person to remove."),
                io.Mask.Input("props_mask", optional=True, tooltip="Things they hold or wear, removed too."),
                io.Int.Input("grow", default=16, min=0, max=128,
                             tooltip="Pixels the removal mask is grown at full resolution (hair, soft edges)."),
                io.Combo.Input("focus", options=list(FOCUS), default="upper body",
                               tooltip="The part of the person the box covers; smaller = sharper fill."),
                io.Float.Input("margin", default=0.3, min=0.0, max=2.0, step=0.05,
                               tooltip="Extra box size around the person, as a fraction of the box."),
                io.Int.Input("short_edge", default=384, min=256, max=1024, step=32,
                             tooltip="Canvas short edge. Sides are multiples of 32 and the area is at most 1.75x "
                                     "the short edge squared: a 16:9 box gets 672x384 at 384 (VOID's native size)."),
                io.Boolean.Input("follow", default=True, tooltip="Box follows the person (else one box for the shot)."),
                io.Boolean.Input("single_object", default=True, optional=True,
                                 tooltip="Box one object only: each frame keeps the mask piece that continues the "
                                         "previous frame's. Turn off to box every piece of the mask (e.g. two "
                                         "people far apart): the box can get much larger, so the fill is softer."),
                _grid_input(VOID_GRID),
            ],
            outputs=[io.Image.Output(display_name="crop", tooltip="The crop at the canvas size, padded for the model."),
                     io.Mask.Output(display_name="crop_mask", tooltip="The mask cut and scaled the same way as the crop."),
                     io.String.Output(display_name="box", tooltip="Where the crop came from, for Paste Crop and Crop With Box."),
                     io.Mask.Output(display_name="valid", tooltip="Where the crop covers the frames: blend the pasted "
                                                                  "clean plate inside it."),
                     io.Int.Output(display_name="width", tooltip="Canvas width of the crop, for the model."), io.Int.Output(display_name="height", tooltip="Canvas height of the crop, for the model."),
                     io.Int.Output(display_name="length", tooltip="Frame count padded for the model; Paste Crop drops the padding.")],
        )

    @classmethod
    def execute(cls, frames, mask, grow, focus, margin, short_edge, follow, props_mask=None,
                single_object=True, frame_grid=VOID_GRID) -> io.NodeOutput:
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        longer = _longer(n, mask=mask, props_mask=props_mask)
        mask = _frames(mask, n, "Inpaint Crop", "mask")
        props_mask = _frames(props_mask, n, "Inpaint Crop", "props_mask")
        dev = comfy.model_management.get_torch_device()
        progress = _Progress((single_object + 2) * n)
        m = torch.empty((n, H, W), dtype=torch.uint8)
        for s, e in _spans(n, progress):
            r = (_mask_resize(mask[s:e].float(), H, W).to(dev) > 0.5).float()
            if props_mask is not None:
                pr = (_mask_resize(props_mask[s:e].float(), H, W).to(dev) > 0.5).float()
                r = torch.maximum(r, pr * (_dilate(r, 160) > 0).float())
            m[s:e] = (_dilate(r, grow) > 0).to(torch.uint8).cpu()
        boxed = _track_one_object(m.float(), progress) > 0 if single_object else _focus_pieces(m > 0, focus)
        # every piece: size the box for the frame that needs the most, not the 90th percentile, so every frame's
        # pieces fit and _crop_boxes keeps them inside
        bw, bh, cw, ch, xy, _ = _crop_boxes(boxed, focus if single_object else "full person", margin, short_edge,
                                            follow, size_quantile=0.9 if single_object else 1.0,
                                            empty="Inpaint Crop: the mask is empty in every frame, so there is "
                                                  "nobody to remove.")
        # frames where a mask piece single_object dropped lies (partly) outside the box, so it isn't removed
        dropped = []
        if single_object:
            for t, (bx, by) in enumerate(xy):
                left = (m[t] > 0) & ~boxed[t]
                left[by:by + bh, bx:bx + bw] = False
                if bool(left.any()):
                    dropped.append(t)
        length = _pad_length(n, FRAME_GRIDS[frame_grid])
        crop = torch.empty((length, ch, cw, 3), dtype=frames.dtype)
        cmask = torch.empty((length, ch, cw), dtype=torch.float32)
        valid = torch.zeros((n, H, W), dtype=torch.float32)
        inset = max(4, min(bw, bh) // 24)
        for s, e in _spans(n, progress):
            patches = torch.stack([frames[t, by:by + bh, bx:bx + bw, :3] for t, (bx, by) in enumerate(xy[s:e], s)])
            mpatches = torch.stack([m[t, by:by + bh, bx:bx + bw] for t, (bx, by) in enumerate(xy[s:e], s)])
            crop[s:e] = _resize(patches.to(dev).float(), ch, cw).to(crop.device, crop.dtype)
            cmask[s:e] = (_mask_resize(mpatches.to(dev).float(), ch, cw) > 0.25).float().cpu()
            for t, (bx, by) in enumerate(xy[s:e], s):
                valid[t, by + (inset if by > 0 else 0):by + bh - (inset if by + bh < H else 0),
                      bx + (inset if bx > 0 else 0):bx + bw - (inset if bx + bw < W else 0)] = 1.0
        if length > n:
            crop[n:] = crop[n - 1]
            cmask[n:] = cmask[n - 1]
        box = json.dumps({"w": bw, "h": bh, "xy": xy, "W": W, "H": H, "grid": FRAME_GRIDS[frame_grid]})
        info = "%s box %dx%d -> %dx%d (%.2fx), %s" % (
            "moving" if follow else "fixed", bw, bh, cw, ch, cw / bw, _padded(n, length, frame_grid))
        info = _stretched(bw, bh, cw, ch, AT_THE_EDGE) + "\n".join([info, *longer])
        if dropped:
            info = ("WARNING: the mask has more than one object, and the box kept only one. In %d of %d frames (%s) "
                    "the other pieces fall outside the box and are not removed. Turn off single_object to box them "
                    "all.\n" % (len(dropped), n, _frame_list(dropped))) + info
        return io.NodeOutput(crop, cmask, box, valid, cw, ch, length, ui=ui.PreviewText(info))


# A piece of the mask this much smaller than the largest one is a speck that would only stretch the box
SPECK = 0.01


def _mask_box(mask, margin, width, height):
    """One box around the mask of every frame, in the shape of the width x height canvas so that nothing is stretched.
    mask [n, H, W] -> ((x, y, w, h), report notes, warnings). A box too large for the frame gives up its margin first. If
    the mask alone doesn't fit in that shape, the box keeps the whole mask and its shape is off."""
    import cv2
    import numpy as np
    area = (mask > 0.01).any(0).cpu().numpy()
    H, W = area.shape
    count, labels, stats = cv2.connectedComponentsWithStats(area.astype(np.uint8), connectivity=8)[:3]
    if count < 2:
        raise ValueError("Crop a Fixed Box: the mask is empty in every frame, so there is no box to take from it.")
    pieces, notes, warnings = stats[1:], [], ""
    keep = pieces[:, cv2.CC_STAT_AREA] >= SPECK * pieces[:, cv2.CC_STAT_AREA].max()
    if not keep.all():
        far = pieces[~keep]
        notes.append("left out %d speck%s of the mask, the largest at (%d, %d)"
                     % (len(far), "" if len(far) == 1 else "s", *far[far[:, cv2.CC_STAT_AREA].argmax()][:2]))
        pieces = pieces[keep]
    x0, y0 = (int(v) for v in pieces[:, :2].min(0))
    x1, y1 = (int(v) for v in (pieces[:, :2] + pieces[:, 2:4]).max(0))
    if (x0, y0, x1, y1) == (0, 0, W, H):
        warnings = ("WARNING: the mask reaches every edge of the frame, so the box is as large as it can be. If the mask "
                    "comes from Stabilize, turn off mark_unseen there.\n")
    shape = width / height
    w, h = max(32, (x1 - x0) * (1 + margin)), max(32, (y1 - y0) * (1 + margin))
    w, h = max(w, h * shape), max(h, w / shape)
    fit = min(1, W / w, H / h)
    if fit < 1:
        w, h = w * fit, h * fit
        if w >= x1 - x0 and h >= y1 - y0:
            notes.append("the margin was reduced to fit the frame")
    w, h = min(W, max(round(w), x1 - x0)), min(H, max(round(h), y1 - y0))
    x = min(max(round((x0 + x1 - w) / 2), 0), W - w)
    y = min(max(round((y0 + y1 - h) / 2), 0), H - h)
    return (x, y, w, h), notes, warnings


BOX_FROM = ["numbers", "mask"]


class FixedBoxCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompFixedBoxCrop",
            display_name="FilmComp: Crop a Fixed Box",
            search_aliases=["filmcomp", "crop", "region crop", "box crop"],
            category=CATEGORY,
            **REPORTING,
            description="Crops a fixed box out of the footage (and a region mask) and scales it to the canvas size you set, padding "
                        "the frame count to the video model's rule (frame_grid) by repeating the last frame. For regenerating a region of a shot "
                        "with a video model (with H3, MiniMax H3 Pro's Frames to AV Latent, with the crop mask as strength). Set box_from to mask "
                        "to fit the box around the mask. Paste the result back with Paste Crop.",
            inputs=[
                io.Image.Input("frames", tooltip="The footage, or a stabilized canvas."),
                io.Mask.Input("mask", optional=True, tooltip="Region mask at the footage's size (one frame or one per "
                                                              "frame), e.g. a strength map: 1 = regenerate, 0 = keep."),
                io.Int.Input("x", default=0, min=0, max=16384, tooltip="Left edge of the box in the footage, px."),
                io.Int.Input("y", default=0, min=0, max=16384, tooltip="Top edge of the box in the footage, px."),
                io.Int.Input("w", default=768, min=32, max=16384, tooltip="Box width in the footage, px."),
                io.Int.Input("h", default=768, min=32, max=16384, tooltip="Box height in the footage, px."),
                io.Int.Input("width", default=768, min=32, max=4096, step=32, tooltip="Canvas width (multiple of 32)."),
                io.Int.Input("height", default=768, min=32, max=4096, step=32, tooltip="Canvas height (multiple of 32)."),
                _grid_input(H3_GRID),
                io.Combo.Input("box_from", options=BOX_FROM, default=BOX_FROM[0], optional=True,
                               tooltip="numbers: the box is x, y, w and h. mask: one box around the mask in every frame, in "
                                       "the shape of the canvas, so nothing is stretched. x, y, w and h are then ignored."),
                io.Float.Input("margin", default=0.25, min=0.0, max=2.0, step=0.05, optional=True,
                               tooltip="box_from mask: extra box size around the mask, as a fraction of its size."),
            ],
            outputs=[io.Image.Output(display_name="crop", tooltip="The crop at the canvas size, padded for the model."),
                     io.Mask.Output(display_name="crop_mask", tooltip="The mask cut and scaled the same way as the crop."),
                     io.String.Output(display_name="box", tooltip="Where the crop came from, for Paste Crop and Crop With Box."),
                     io.Int.Output(display_name="width", tooltip="Canvas width of the crop, for the model."),
                     io.Int.Output(display_name="height", tooltip="Canvas height of the crop, for the model."),
                     io.Int.Output(display_name="length", tooltip="Frame count padded for the model; Paste Crop drops the padding.")],
        )

    @classmethod
    def execute(cls, frames, x, y, w, h, width, height, mask=None, frame_grid=H3_GRID, box_from=BOX_FROM[0],
                margin=0.25) -> io.NodeOutput:
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Crop a Fixed Box", "mask")
        notes, warnings = [], ""
        if box_from == BOX_FROM[1]:
            if mask is None:
                raise ValueError("Crop a Fixed Box: box_from is set to mask, so connect a mask.")
            (x, y, w, h), notes, warnings = _mask_box(_mask_resize(mask.float(), H, W), margin, width, height)
        if x >= W or y >= H:
            raise ValueError("Crop a Fixed Box: the box starts at (%d, %d), outside the %dx%d frames. On a stabilized "
                             "canvas, add Stabilize's offset_x and offset_y to a point of the original frame."
                             % (x, y, W, H))
        x, y = min(x, W - 1), min(y, H - 1)
        asked = (w, h)
        w, h = min(w, W - x), min(h, H - y)
        crop = torch.cat([_resize(frames[s:e, y:y + h, x:x + w, :3], height, width)
                          for s, e in _spans(n, _Progress(n))])
        length = _pad_length(n, FRAME_GRIDS[frame_grid])
        if length > n:
            crop = torch.cat([crop, crop[-1:].repeat(length - n, 1, 1, 1)])
        if mask is None:
            cm = torch.ones((length, height, width))
        else:
            m = _mask_resize(mask.float(), H, W)[:, y:y + h, x:x + w].cpu()
            cm = F.interpolate(m[:, None], size=(height, width), mode="nearest")[:, 0]
            if cm.shape[0] < length:
                cm = torch.cat([cm, cm[-1:].repeat(length - cm.shape[0], 1, 1)])
        box = json.dumps({"w": w, "h": h, "xy": [[x, y]] * n, "W": W, "H": H, "grid": FRAME_GRIDS[frame_grid]})
        info = "box %dx%d at (%d, %d) -> canvas %dx%d (%.2fx by %.2fx), %s" % (
            w, h, x, y, width, height, width / w, height / h, _padded(n, length, frame_grid))
        info = _stretched(w, h, width, height, "Give both the same shape, for example with a %dx%d canvas."
                          % _canvas_for(w, h, min(width, height))) + "\n".join([info, *notes, *longer])
        info = warnings + info
        if (w, h) != asked:
            info = ("WARNING: the %dx%d box runs past the %dx%d frames, so it was cut to %dx%d. Move it inside the "
                    "frames or make it smaller.\n" % (*asked, W, H, w, h)) + info
        return io.NodeOutput(crop, cm[:length], box, width, height, length, ui=ui.PreviewText(info))


NODES = [PersonCrop, PasteCrop, CropWithBox, InpaintCrop, FixedBoxCrop]
