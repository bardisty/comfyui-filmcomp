"""Clean plates: the background behind a person, from other frames."""
import math

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .ops import BATCH, REPORTING, _background_flows, _blur, _dilate, _frames, _mask_resize, _moving_fill

CATEGORY = "FilmComp/Plate"


def _moving_clean_plate(original, need, busy, n, h, w, search_frames, k, gen_g, dev):
    """Clean plate for a moving camera (see _moving_fill). -> (plate, valid, filled px, needed px)."""
    out = original[:n, ..., :3].clone()
    valid = torch.ones((n, h, w), dtype=torch.float32)
    pbar = comfy.utils.ProgressBar(2 * n)
    flows = _background_flows(original, busy, n, h, w, dev, pbar)
    filled = total = 0
    for t in range(n):
        pbar.update(1)
        nd = need[t].to(dev)
        res = _moving_fill(original, busy, flows, t, nd, n, search_frames, k, gen_g, dev)
        if res is None:
            continue
        y0, y1, x0, x1, fill, wgt = res
        crop = out[t, y0:y1, x0:x1].to(dev)
        out[t, y0:y1, x0:x1] = (crop * (1 - wgt[..., None]) + fill.movedim(0, -1).to(crop.dtype) * wgt[..., None]).cpu()
        valid[t, y0:y1, x0:x1] = torch.where(nd[y0:y1, x0:x1], wgt, torch.ones_like(wgt)).cpu()
        filled += int((wgt > 0).sum())
        total += int(nd.sum())
    return out, valid, filled, total


class TemporalCleanPlate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompTemporalCleanPlate",
            display_name="FilmComp: Temporal Clean Plate",
            search_aliases=["filmcomp", "clean plate", "object removal", "remove person", "inpaint"],
            category=CATEGORY,
            **REPORTING,
            description="Removes a person from footage using the real background from other frames: each pixel the "
                        "person covers is filled from the nearest frames where it is visible (camera: locked off), "
                        "or followed there along the background's motion (camera: moving). "
                        "Feed it to Replacement Composite's clean_plate, so wherever the original person stood but the "
                        "new one doesn't, the shot shows the film's own background instead of the render's.",
            inputs=[
                io.Image.Input("original", tooltip="The source footage."),
                io.Mask.Input("remove_mask", tooltip="The person to remove (e.g. Pick Tracked Person's mask)."),
                io.Mask.Input("props_mask", optional=True, tooltip="Things they hold or wear, removed too."),
                io.Mask.Input("exclude_mask", optional=True,
                              tooltip="Other people: their pixels are never used as background."),
                io.Int.Input("grow", default=24, min=0, max=128,
                             tooltip="Pixels around the person that are filled (covers flyaway hair and the soft edge)."),
                io.Int.Input("frames_averaged", default=3, min=1, max=16,
                             tooltip="Each pixel averages this many of the nearest frames where it is visible (fresh grain "
                                     "is added back), so a long hold doesn't show frozen grain."),
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1, advanced=True,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the grain added back to averaged pixels."),
                io.Combo.Input("camera", options=["locked off", "moving"], default="locked off", optional=True,
                               tooltip="locked off: for a camera on a tripod, or a stabilized shot. moving: for pans "
                                       "and tracking shots. Each covered pixel is followed along the background's "
                                       "motion (optical flow) into the frames before and after until the person no "
                                       "longer covers it there. Background the person never uncovers within "
                                       "search_frames keeps the original (valid = 0 there)."),
                io.Int.Input("search_frames", default=24, min=1, max=96, optional=True, advanced=True,
                             tooltip="camera: moving. How many frames before and after are searched for each "
                                     "covered pixel. Further is less exact (the background's motion is followed "
                                     "frame by frame)."),
            ],
            outputs=[io.Image.Output(display_name="clean_plate", tooltip="The footage with the person replaced by background from other frames."),
                     io.Mask.Output(display_name="valid", tooltip="1 where the plate is background from other frames, "
                                                                  "0 where it kept the original.")],
        )

    @classmethod
    def execute(cls, original, remove_mask, grow, frames_averaged, props_mask=None, exclude_mask=None,
                seed=0, camera="locked off", search_frames=24) -> io.NodeOutput:
        n = original.shape[0]
        node = "Temporal Clean Plate"
        remove_mask = _frames(remove_mask, n, node, "remove_mask")
        props_mask = _frames(props_mask, n, node, "props_mask")
        exclude_mask = _frames(exclude_mask, n, node, "exclude_mask")
        h, w = original.shape[1], original.shape[2]
        dev = comfy.model_management.get_torch_device()

        def masks(m):
            return None if m is None else (_mask_resize(m[:n].float(), h, w) > 0.5)

        rm, pm, ex = masks(remove_mask), masks(props_mask), masks(exclude_mask)
        need = torch.zeros((n, h, w), dtype=torch.bool)
        busy = torch.zeros((n, h, w), dtype=torch.bool)
        for s in range(0, n, BATCH):
            e = min(n, s + BATCH)
            r = rm[s:e].to(dev).float()
            if pm is not None:
                r = torch.maximum(r, pm[s:e].to(dev).float() * (_dilate(r, 160) > 0).float())
            need[s:e] = (_dilate(r, grow) > 0).cpu()
            b = _dilate(r, grow + 8)
            if ex is not None:
                b = torch.maximum(b, _dilate(ex[s:e].to(dev).float(), 8))
            busy[s:e] = (b > 0).cpu()
        out = original[:n, ..., :3].clone()
        valid = torch.ones((n, h, w), dtype=torch.float32)
        if not bool(need.any()):
            return io.NodeOutput(out, valid, ui=ui.PreviewText("nothing to remove"))
        if camera == "moving":
            out, valid, filled, total = _moving_clean_plate(original, need, busy, n, h, w, int(search_frames),
                                                            int(frames_averaged),
                                                            torch.Generator(device=dev).manual_seed(seed), dev)
            info = ("filled %.1f%% of the removed area from other frames along the background's motion; the rest is "
                    "uncovered nowhere within search_frames and keeps the original (valid = 0 there)"
                    % (100.0 * filled / max(total, 1)))
            return io.NodeOutput(out, valid, ui=ui.PreviewText(info))
        ys, xs = torch.nonzero(need.any(0), as_tuple=True)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1

        # camera check: on background visible in both frames, a locked-off shot changes by grain only; a moving camera
        # changes everything (median absolute difference, 0..255 levels, frames ~1 s apart)
        gray = original[:n, ..., :3].mean(-1)
        gap = min(n - 1, 24)
        changes = []
        for t in range(0, n - gap, max(1, (n - gap) // 8)):
            both = (~busy[t] & ~busy[t + gap])
            if int(both.sum()) > 10000:
                changes.append(float((gray[t] - gray[t + gap]).abs()[both].median()) * 255)
        worst = max(changes or [0.0])
        film = original[:n, y0:y1, x0:x1, :3].to(dev, torch.float16)
        free = (~busy[:, y0:y1, x0:x1]).to(dev)
        needc = need[:, y0:y1, x0:x1].to(dev)
        ever = free.any(0)
        # grain: frame-to-frame difference over background visible in both (static camera)
        diffs = []
        for t in range(0, n - 1, max(1, n // 16)):
            both = (free[t] & free[t + 1]).unsqueeze(-1)
            d = (film[t + 1] - film[t]).float()
            d = d - _blur(d.movedim(-1, 0)[None], 4.0)[0].movedim(0, -1)  # drop slow light changes
            diffs.append((d[both.expand_as(d)].reshape(-1, 3).std(0) / math.sqrt(2)) if both.any() else None)
        diffs = [d for d in diffs if d is not None]
        grain = torch.stack(diffs).median(0).values if diffs else torch.zeros(3, device=dev)
        gen_g = torch.Generator(device=dev).manual_seed(seed)
        k = int(frames_averaged)
        filled = 0
        total = 0
        pbar = comfy.utils.ProgressBar(n)
        for t in range(n):
            nd = needc[t]
            todo = nd & ever
            acc = torch.zeros(film.shape[1:], device=dev, dtype=torch.float32)
            cnt = torch.zeros(film.shape[1:3], device=dev, dtype=torch.float32)
            for dist in range(1, n):
                for src in (t - dist, t + dist):
                    if 0 <= src < n:
                        take = todo & free[src] & (cnt < k)
                        acc += film[src].float() * take.unsqueeze(-1)
                        cnt += take.float()
                if dist % 8 == 0 and not bool((todo & (cnt < k)).any()):
                    break
            got = cnt > 0
            fill = acc / cnt.clamp(min=1).unsqueeze(-1)
            # averaging k frames cuts their grain by sqrt(k): add the rest back
            noise = _blur(torch.randn((1, 1) + fill.shape[:2], device=dev, generator=gen_g), 0.6)[0, 0]
            noise = noise / noise.std().clamp(min=1e-6)
            chroma = torch.randn(fill.shape, device=dev, generator=gen_g) * 0.3
            amp = (1 - 1 / cnt.clamp(min=1)).clamp(min=0).sqrt().unsqueeze(-1) * grain
            fill = (fill + (noise.unsqueeze(-1) + chroma) / math.sqrt(1.09) * amp).clamp(0, 1)
            sel = (nd & got).unsqueeze(-1)
            crop = out[t, y0:y1, x0:x1].to(dev)
            out[t, y0:y1, x0:x1] = torch.where(sel, fill.to(crop.dtype), crop).cpu()
            valid[t, y0:y1, x0:x1] = (~nd | got).float().cpu()
            filled += int((nd & got).sum())
            total += int(nd.sum())
            pbar.update(1)
        info = ("filled %.1f%% of the removed area from other frames; the rest is never uncovered and keeps the "
                "original (valid = 0 there). Background change between frames: %.1f levels"
                % (100.0 * filled / max(total, 1), worst))
        if worst > 6:
            info = ("WARNING: the camera moves, so locked off fills from the wrong places. Set camera to moving, or "
                    "stabilize the shot first (Track Camera, Stabilize).\n") + info
        return io.NodeOutput(out, valid, ui=ui.PreviewText(info))

class CleanStaticArea(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .camera import CameraTrack
        return io.Schema(
            node_id="FilmCompCleanStaticArea",
            display_name="FilmComp: Clean Static Area",
            search_aliases=["filmcomp", "clean plate", "object removal", "remove cars", "median"],
            category=CATEGORY,
            **REPORTING,
            description="Removes what moves across an area that holds still (a person in front of a parked car, a "
                        "reflection sliding over its door): every pixel of the area becomes its median over the frames "
                        "where it is visible. Use it on stabilized frames when the camera moves. With exclude (the "
                        "person, per frame), only frames where they don't cover the pixel count, and pixels visible in "
                        "too few frames are left alone (the mask output says which were cleaned). The result has no "
                        "moving grain of its own, so put the area inside Film Grain Match's region.",
            inputs=[
                io.Image.Input("frames", tooltip="The shot, stabilized if the camera moves."),
                io.Mask.Input("mask", tooltip="The area to clean (one mask). A mask the size of the frames is used as "
                                              "it is; a mask the size of the original shot is moved with the track."),
                CameraTrack.Input("track", optional=True,
                                  tooltip="The track the frames were stabilized with, to move shot-sized masks onto "
                                          "the stabilized canvas."),
                io.Mask.Input("exclude", optional=True,
                              tooltip="What to remove, per frame, in the original shot (e.g. SAM 3 masks of the "
                                      "person). Frames where it covers a pixel don't count for that pixel."),
                io.Int.Input("exclude_grow", default=16, min=0, max=128,
                             tooltip="Grow exclude by this many px (motion blur and soft edges the matte misses)."),
                io.Int.Input("min_frames", default=8, min=1, max=1000,
                             tooltip="A pixel is cleaned only if it is visible in at least this many frames."),
                io.Boolean.Input("fill_unseen", default=False,
                                 tooltip="Fill the pixels visible in too few frames from the cleaned pixels around them "
                                         "(spatial inpainting), so the whole area is cleaned. Good for smooth surfaces "
                                         "like car paint; on detailed areas leave them to a model instead."),
                io.Int.Input("grow", default=0, min=0, max=128, tooltip="Grow the area by this many px."),
                io.Float.Input("feather", default=4.0, min=0.0, max=64.0, step=0.5, tooltip="Edge softness, px."),
                io.Int.Input("percentile", default=50, min=1, max=99,
                             tooltip="50 = median of the frames that count."),
            ],
            outputs=[io.Image.Output(display_name="frames"),
                     io.Mask.Output(display_name="mask", tooltip="Where the frames were cleaned, with its soft edge.")],
        )

    @classmethod
    def execute(cls, frames, mask, exclude_grow, min_frames, grow, feather, percentile, fill_unseen=False, track=None,
                exclude=None) -> io.NodeOutput:
        import cv2
        import numpy as np
        exclude = _frames(exclude, frames.shape[0], "Clean Static Area", "exclude")
        from .camera import _margins, _shifted
        dev = comfy.model_management.get_torch_device()
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        moved = track is not None and (W, H) != (track["width"], track["height"])
        if track is not None and n > len(track["matrices"]):
            raise ValueError("Clean Static Area: the frames have %d frames but the track has only %d. Connect the "
                             "frames the track was measured on (or their stabilized canvas)."
                             % (n, len(track["matrices"])))
        ox, oy = _margins(track)[:2] if moved else (0, 0)

        def to_frames(m2d, t):
            """[h, w] float numpy in shot coordinates -> [H, W] on the frames (moved with the track if needed)."""
            if track is not None and m2d.shape == (track["height"], track["width"]) and moved:
                return cv2.warpPerspective(m2d, _shifted(track, t, ox, oy), (W, H), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT)
            return cv2.resize(m2d, (W, H), interpolation=cv2.INTER_LINEAR) if m2d.shape != (H, W) else m2d

        m0 = mask[0].float().cpu().numpy().astype(np.float32)
        if m0.shape != (H, W) and track is not None:
            src = cv2.resize(m0, (track["width"], track["height"])) if m0.shape != (track["height"], track["width"]) else m0
            area = np.zeros((H, W), np.float32)
            for t in range(len(track["matrices"])):
                area = np.maximum(area, to_frames(src, t))
        else:
            area = to_frames(m0, 0)
        hard = torch.from_numpy((area > 0.5).astype(np.float32))
        if grow > 0:
            hard = _dilate(hard[None].to(dev), grow)[0].cpu()
        if not bool(hard.any()):
            return io.NodeOutput(frames, torch.zeros((1, H, W)), ui=ui.PreviewText("the mask is empty: nothing to clean"))
        ys, xs = torch.nonzero(hard, as_tuple=True)
        pad = int(3 * feather) + 2
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H)
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
        bh, bw = y1 - y0, x1 - x0
        # which frames count for each pixel of the box
        ok = torch.ones((n, bh, bw), dtype=torch.bool)
        if exclude is not None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exclude_grow + 1, 2 * exclude_grow + 1))
            for t in range(n):
                e = exclude[min(t, exclude.shape[0] - 1)].float().cpu().numpy().astype(np.float32)
                e = (e > 0.5).astype(np.uint8)
                if exclude_grow > 0:
                    e = cv2.dilate(e, k)
                e = to_frames(e.astype(np.float32), t) if track is not None else cv2.resize(e.astype(np.float32), (W, H))
                ok[t] = torch.from_numpy(e[y0:y1, x0:x1] < 0.5)
        if moved:
            # on a canvas with margins, a frame only shows the picture inside its own footprint; Stabilize fills the
            # rest by repeating edge pixels, which would leave streaks in the median along edges that the camera
            # rarely reaches
            ones = np.ones((track["height"], track["width"]), np.float32)
            k3 = np.ones((5, 5), np.uint8)
            for t in range(n):
                fp = cv2.erode((to_frames(ones, t) > 0.999).astype(np.uint8), k3)
                ok[t] &= torch.from_numpy(fp[y0:y1, x0:x1] > 0)
        count = ok.sum(0)
        q = percentile / 100.0
        plate = torch.zeros((bh, bw, frames.shape[3]), dtype=torch.float32)
        pbar = comfy.utils.ProgressBar(bh)
        for r in range(0, bh, 16):   # per-pixel quantile over the frames that count, in strips (memory)
            r1 = min(r + 16, bh)
            strip = frames[:, y0 + r:y0 + r1, x0:x1].to(dev).float()
            okr = ok[:, r:r1].to(dev)[..., None]
            strip = torch.where(okr, strip, torch.full_like(strip, float("nan")))
            plate[r:r1] = torch.nanquantile(strip, q, dim=0).nan_to_num(0.0).cpu()
            pbar.update(r1 - r)
        seen = (count >= min_frames)
        inside = hard[y0:y1, x0:x1] > 0.5
        clear = float((inside & seen).sum()) / max(float(inside.sum()), 1.0)
        info = "cleaned %.1f%% of the area from frames where it is clear (at least min_frames = %d)" % (
            100 * clear, min_frames)
        if clear < 0.999:
            info += ("; the other %.1f%% is %s" % (100 * (1 - clear), "filled from the pixels around it"
                     if fill_unseen else "left as it is (turn on fill_unseen or lower min_frames)"))
        if fill_unseen:
            holes = (~seen).numpy().astype(np.uint8)   # every unseen pixel of the box, so none feeds the fill as black
            if ((hard[y0:y1, x0:x1] > 0.5) & ~seen).any():
                p8 = (plate.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
                filled = cv2.inpaint(np.ascontiguousarray(p8[..., :3]), cv2.dilate(holes, np.ones((3, 3), np.uint8)), 7,
                                     cv2.INPAINT_TELEA).astype(np.float32) / 255
                h_t = torch.from_numpy(holes.astype(bool))
                plate[..., :3] = torch.where(h_t[..., None], torch.from_numpy(filled), plate[..., :3])
            seen = torch.ones_like(seen)
        cleanable = hard[y0:y1, x0:x1] * seen.float()
        alpha = _blur(cleanable[None, None].to(dev), float(feather))[0, 0].clamp(0, 1) if feather > 0 else cleanable.to(dev)
        alpha = alpha * seen.float().to(dev)   # never blend in a pixel that couldn't be cleaned
        a = alpha.cpu()[..., None]
        out = frames.clone()
        out[:, y0:y1, x0:x1] = (frames[:, y0:y1, x0:x1] * (1 - a) + plate[None] * a).to(out.dtype)
        full = torch.zeros((1, H, W))
        full[0, y0:y1, x0:x1] = alpha.cpu()
        return io.NodeOutput(out, full, ui=ui.PreviewText(info))


NODES = [TemporalCleanPlate, CleanStaticArea]
