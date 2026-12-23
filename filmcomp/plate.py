"""Clean plates: the background behind a person, from other frames."""
import math
import re

import cv2
import numpy as np
import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .ops import (BATCH, REPORTING, _Progress, _background_flows, _blur, _dilate, _frames, _listed, _longer, _map_pool,
                  _mask_resize, _moving_fill, _sample_batch, _spans, _stage_moving)

CATEGORY = "FilmComp/Plate"
# a pixel counts as fully recovered from this weight on: what is left of the original (at most 1%) is under 3 of 255
# levels even against a white subject, and float sums that should reach 1 land a hair below it
FULL = 0.99


def _recovered(valid, need):
    """Shares of the removed area (%): fully recovered, partly recovered (blended with the original), not recovered."""
    v = valid[need]
    total = max(v.numel(), 1)
    full, part = int((v >= FULL).sum()), int(((v > 0) & (v < FULL)).sum())
    return 100.0 * full / total, 100.0 * part / total, 100.0 * (v.numel() - full - part) / total


def _gaps(valid):
    """What an inpainting model still has to fill. It costs no memory when nothing is left."""
    gaps = valid < FULL
    return gaps.float() if bool(gaps.any()) else torch.zeros((1, 1, 1)).expand(valid.shape)


def _moving_clean_plate(original, need, busy, n, h, w, search_frames, k, gen_g, dev):
    """Clean plate for a moving camera (see _moving_fill). -> (plate, valid)."""
    out = original[:n, ..., :3].clone()
    valid = torch.ones((n, h, w), dtype=torch.float32)
    progress = _Progress(2 * (n - 1) + 20 * n)   # a frame's fill takes about as long as 20 flows
    flows = _background_flows(original, busy, n, h, w, dev, progress)
    orig_dev, busy_dev = _stage_moving(original, busy, n, dev)
    for t in range(n):
        nd = need[t].to(dev)
        res = _moving_fill(original, busy, flows, t, nd, n, search_frames, k, gen_g, dev,
                           orig_dev=orig_dev, busy_dev=busy_dev)
        progress.update(20)
        if res is None:
            continue
        y0, y1, x0, x1, fill, wgt = res
        crop = orig_dev[t, :, y0:y1, x0:x1].movedim(0, -1).to(out.dtype) if orig_dev is not None else out[t, y0:y1, x0:x1].to(dev)
        out[t, y0:y1, x0:x1] = (crop * (1 - wgt[..., None]) + fill.movedim(0, -1).to(crop.dtype) * wgt[..., None]).cpu()
        valid[t, y0:y1, x0:x1] = torch.where(nd[y0:y1, x0:x1], wgt, torch.ones_like(wgt)).cpu()
    return out, valid


def _residual_shifts(gray, busy):
    """Subpixel displacements from one common background, without accumulating drift.
    Accepts either [n, H, W] grayscale or [n, H, W, C] RGB frames."""
    from .camera import _flow_pairs

    n = len(gray)
    reference = n // 2
    shifts = np.zeros((n, 2), dtype=np.float32)
    is_rgb = gray.ndim == 4

    def _gray_u8(t):
        arr = gray[t, ..., :3].detach().cpu().numpy().astype(np.float32, copy=False) if is_rgb else gray[t].detach().cpu().numpy().astype(np.float32, copy=False)
        g = arr.mean(axis=-1) if is_rgb else arr
        return np.rint(np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)

    ref = _gray_u8(reference)
    ref_vis = (~busy[reference]).byte().numpy() * 255
    erode_k = np.ones((9, 9), np.uint8)
    ref_pts = cv2.goodFeaturesToTrack(ref, 1200, 0.005, 7, mask=cv2.erode(ref_vis, erode_k), blockSize=7)

    def _shift_one(t):
        visible = (~(busy[t] | busy[reference])).byte().numpy() * 255
        visible = cv2.erode(visible, erode_k)
        frame = _gray_u8(t)
        p, q = _flow_pairs(ref, frame, visible, max_pts=600, pts_a=ref_pts)
        if len(p) < 12:
            return t, None
        delta = q - p
        med = np.median(delta, axis=0)
        good = np.max(np.abs(delta - med), axis=1) < 0.5
        if good.sum() >= max(12, len(p) / 2) and np.abs(med).max() <= 1.5:
            return t, np.median(delta[good], axis=0)
        return t, None

    others = [t for t in range(n) if t != reference]
    for t, sh in _map_pool(_shift_one, others):
        if sh is not None:
            shifts[t] = sh
    return shifts


def _join_plate(crop, fill, core, got, feather, match, exclude):
    """Match only on visible background and feather strictly outside the removal area."""
    weight = core.float()
    if feather:
        distance = cv2.distanceTransform((~core).byte().cpu().numpy(), cv2.DIST_L2, 5)
        ramp = (1 - torch.from_numpy(distance).to(core.device) / (feather + 1)).clamp(0, 1)
        weight = ramp.square() * (3 - 2 * ramp)
    visible = ~core & got
    if exclude is not None:
        visible &= ~exclude
    if match:
        # A normalized low-pass estimate from the outer ring. Bound outliers from
        # moving objects and never measure the performer or invalid donor pixels.
        d_rgb = crop.float() - fill
        delta = 0.2126 * d_rgb[..., 0] + 0.7152 * d_rgb[..., 1] + 0.0722 * d_rgb[..., 2]
        ring = visible.float()
        num, den = _blur(torch.stack((delta.clamp(-0.08, 0.08) * ring, ring))[None], 10.0)[0]
        fill = fill + (match * num / den.clamp_min(0.025))[..., None]
    weight *= (core & got) | visible
    if not feather and not match:
        return torch.where(weight[..., None] > 0, fill, crop), weight
    return torch.lerp(crop.float(), fill.clamp(0, 1), weight[..., None]), weight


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
                                       "search_frames keeps the original (valid = 0 there); background other frames "
                                       "show only at the edge of their view, or through an unsure motion match, is "
                                       "blended with it (valid between 0 and 1)."),
                io.Int.Input("search_frames", default=24, min=1, max=96, optional=True, advanced=True,
                             tooltip="camera: moving. How many frames before and after are searched for each "
                                     "covered pixel. Further is less exact (the background's motion is followed "
                                     "frame by frame)."),
                io.Int.Input("edge_feather", optional=True, default=0, min=0, max=48,
                             tooltip="Locked off: feather this many pixels outside the fully removed area."),
                io.Float.Input("luma_match", optional=True, default=0.0, min=0, max=1, step=0.05,
                               tooltip="Locked off: match donor brightness to visible background near the join."),
                io.Boolean.Input("subpixel_align", optional=True, default=False,
                                 tooltip="Locked off: correct small residual translations on stabilized film."),
            ],
            outputs=[io.Image.Output(display_name="clean_plate", tooltip="The footage with the person replaced by background from other frames."),
                     io.Mask.Output(display_name="valid",
                                    tooltip="Inside the removal area: 1 where the plate is background from other "
                                            "frames, 0 where it kept the original (the person is still there), and "
                                            "in between where camera: moving blended the two. Outside it: 1, where "
                                            "the original is kept and has no one to remove."),
                     io.Mask.Output(display_name="cleanup",
                                    tooltip="How much of each pixel comes from other frames (0 to 1): valid inside "
                                            "the removal area, 0 outside it except for the edge_feather ring "
                                            "(camera: locked off)."),
                     io.Mask.Output(display_name="gaps",
                                    tooltip="What still needs filling, for an inpainting model: 1 where valid is below "
                                            "0.99, 0 elsewhere.")],
        )

    @classmethod
    def execute(cls, original, remove_mask, grow, frames_averaged, props_mask=None, exclude_mask=None,
                seed=0, camera="locked off", search_frames=24, edge_feather=0, luma_match=0.0,
                subpixel_align=False) -> io.NodeOutput:
        n = original.shape[0]
        node = "Temporal Clean Plate"
        longer = _longer(n, remove_mask=remove_mask, props_mask=props_mask, exclude_mask=exclude_mask)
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
        for s, e in _spans(n):
            r = rm[s:e].to(dev).float()
            if pm is not None:
                r = torch.maximum(r, pm[s:e].to(dev).float() * (_dilate(r, 160) > 0).float())
            need[s:e] = (_dilate(r, grow) > 0).cpu()
            b = _dilate(r, grow + 8)
            if ex is not None:
                b = torch.maximum(b, _dilate(ex[s:e].to(dev).float(), 8))
            busy[s:e] = (b > 0).cpu()
        if not bool(need.any()):
            return io.NodeOutput(original[..., :3].clone(), torch.ones_like(need, dtype=torch.float32),
                                 need.float(), need.float(), ui=ui.PreviewText("nothing to remove"))
        if camera == "moving":
            out, valid = _moving_clean_plate(original, need, busy, n, h, w, int(search_frames), int(frames_averaged),
                                             torch.Generator(device=dev).manual_seed(seed), dev)
            info = ("fully recovered %.1f%% of the removed area from other frames along the background's motion; "
                    "%.1f%% is partly recovered and blended with the original (0 < valid < 0.99); the other %.1f%% is "
                    "uncovered nowhere within search_frames and keeps the original (valid = 0 there)"
                    % _recovered(valid, need))
            info = "\n".join([info, *longer])
            ignored = [name for name, on in (("edge_feather", edge_feather), ("luma_match", luma_match),
                                             ("subpixel_align", subpixel_align)) if on]
            if ignored:
                info = ("WARNING: %s had no effect, because camera is set to moving. Stabilize the shot and choose locked "
                        "off to use %s.\n" % (_listed(ignored), "it" if len(ignored) == 1 else "them")) + info
            return io.NodeOutput(out, valid, valid * need, _gaps(valid), ui=ui.PreviewText(info))
        out = original[:n, ..., :3].clone()
        valid = torch.ones((n, h, w), dtype=torch.float32)
        cleanup = torch.zeros_like(valid)
        border = max(edge_feather, 12 if luma_match else 0)
        any_need = need.any(0)
        ys = torch.nonzero(any_need.any(1), as_tuple=False)
        xs = torch.nonzero(any_need.any(0), as_tuple=False)
        y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1

        pad = border + (6 if subpixel_align else 0)
        y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
        x0, x1 = max(0, x0 - pad), min(w, x1 + pad)

        # camera check: on background visible in both frames, a locked-off shot changes by grain only; a moving camera
        # changes everything (median absolute difference, 0..255 levels, frames ~1 s apart)
        gap = min(n - 1, 24)
        changes = []
        for t in range(0, n - gap, max(1, (n - gap) // 8)):
            both = (~busy[t] & ~busy[t + gap])
            if int(both.sum()) > 10000:
                ga, gb = original[t, ..., :3].mean(-1), original[t + gap, ..., :3].mean(-1)
                changes.append(float((ga - gb).abs()[both].median()) * 255)
        worst = max(changes or [0.0])
        film = original[:n, y0:y1, x0:x1, :3].to(dev, torch.float16)
        free = (~busy[:, y0:y1, x0:x1]).to(dev)
        needc = need[:, y0:y1, x0:x1].to(dev)
        if subpixel_align:
            shifts = _residual_shifts(original[:n], busy)
            py, px = torch.meshgrid(torch.arange(y1 - y0, device=dev, dtype=torch.float32),
                                    torch.arange(x1 - x0, device=dev, dtype=torch.float32), indexing="ij")
        avail = free.sum(0, dtype=torch.int16)
        ever = avail > 0
        # grain: frame-to-frame difference over background visible in both (static camera)
        diffs = []
        for t in range(0, n - 1, max(1, n // 16)):
            both = (free[t] & free[t + 1]).unsqueeze(-1)
            d = (film[t + 1] - film[t]).float()
            d = d - _blur(d.movedim(-1, 0)[None], 4.0)[0].movedim(0, -1)  # drop slow light changes
            diffs.append((d[both.expand_as(d)].reshape(-1, 3).std(0) / math.sqrt(2)) if both.sum() > 1 else None)
        diffs = [d for d in diffs if d is not None]
        grain = torch.stack(diffs).median(0).values if diffs else torch.zeros(3, device=dev)
        gen_g = torch.Generator(device=dev).manual_seed(seed)
        k = int(frames_averaged)
        filled_t = torch.zeros((), device=dev, dtype=torch.int64)
        total_t = torch.zeros((), device=dev, dtype=torch.int64)
        ch, cw = film.shape[1], film.shape[2]
        chunk_sz = max(4, min(32, (32 << 20) // max(1, ch * cw * 2)))
        progress = _Progress(n)
        for t in range(n):
            nd = needc[t]
            todo = (_dilate(nd[None].float(), border)[0] > 0) & ever if border else nd & ever
            target_cnt = (avail - free[t].to(torch.int16)).clamp(max=k)
            acc = torch.zeros(film.shape[1:], device=dev, dtype=torch.float32)
            cnt_i = torch.zeros((ch, cw), device=dev, dtype=torch.int16)
            order = [src for dist in range(1, n) for src in (t - dist, t + dist) if 0 <= src < n]
            for o0 in range(0, len(order), chunk_sz):
                need_more = todo & (cnt_i < target_cnt)
                if o0 > 0 and not bool(need_more.any()):
                    break
                chunk = order[o0:o0 + chunk_sz]
                f_ord = free[chunk]
                rem = (k - cnt_i).clamp(min=0)
                rank = f_ord.cumsum(0, dtype=torch.int16)
                take_all = f_ord & (rank <= rem[None]) & need_more[None]
                active_local = torch.nonzero(take_all.any(dim=(1, 2)), as_tuple=False).reshape(-1).tolist()
                if not active_local:
                    continue
                unwarped, warped = [], []
                for li in active_local:
                    src = chunk[li]
                    if subpixel_align:
                        dx, dy = shifts[src] - shifts[t]
                        if max(abs(dx), abs(dy)) > 0.025:
                            warped.append((li, src, float(dx), float(dy)))
                            continue
                    unwarped.append((li, src))
                for u0 in range(0, len(unwarped), BATCH):
                    ug = unwarped[u0:u0 + BATCH]
                    srcs = [s_ for _, s_ in ug]
                    lis = [l_ for l_, _ in ug]
                    acc += (film[srcs].float() * take_all[lis].unsqueeze(-1)).sum(0)
                for w0 in range(0, len(warped), BATCH):
                    wg = warped[w0:w0 + BATCH]
                    srcs = [s_ for _, s_, _, _ in wg]
                    lis = [l_ for l_, _, _, _ in wg]
                    dxs = torch.tensor([dx_ for _, _, dx_, _ in wg], device=dev, dtype=torch.float32)[:, None, None]
                    dys = torch.tensor([dy_ for _, _, _, dy_ in wg], device=dev, dtype=torch.float32)[:, None, None]
                    donors = _sample_batch(film[srcs].float().movedim(-1, 1), px[None] + dxs, py[None] + dys,
                                           mode="bicubic").movedim(1, -1)
                    acc += (donors * take_all[lis].unsqueeze(-1)).sum(0)
                cnt_i = cnt_i + take_all[active_local].sum(0, dtype=torch.int16)
            cnt = cnt_i.float()
            got = cnt_i > 0
            fill = acc / cnt.clamp(min=1).unsqueeze(-1)
            # averaging k frames cuts their grain by sqrt(k): add the rest back
            noise = _blur(torch.randn((1, 1) + fill.shape[:2], device=dev, generator=gen_g), 0.6)[0, 0]
            noise = noise / noise.std(unbiased=noise.numel() > 1).clamp(min=1e-6)
            chroma = torch.randn(fill.shape, device=dev, generator=gen_g) * 0.3
            amp = (1 - 1 / cnt.clamp(min=1)).clamp(min=0).sqrt().unsqueeze(-1) * grain
            fill = (fill + (noise.unsqueeze(-1) + chroma) / math.sqrt(1.09) * amp).clamp(0, 1)
            crop = out[t, y0:y1, x0:x1].to(dev)
            exclude = ex[t, y0:y1, x0:x1].to(dev) if ex is not None else None
            joined, weight = _join_plate(crop, fill, nd, got, edge_feather, luma_match, exclude)
            out[t, y0:y1, x0:x1] = joined.to(crop.dtype).cpu()
            cleanup[t, y0:y1, x0:x1] = weight.cpu()
            valid[t, y0:y1, x0:x1] = (~nd | got).float().cpu()
            filled_t += (nd & got).sum()
            total_t += nd.sum()
            progress.update()
        filled, total = int(filled_t), int(total_t)
        share = 100.0 * filled / max(total, 1)
        info = ("fully recovered %.1f%% of the removed area from other frames; the other %.1f%% is never uncovered "
                "and keeps the original (valid = 0 there). Background change between frames: %.1f levels"
                % (share, 100.0 - share, worst))
        if subpixel_align:
            peak = np.linalg.norm(shifts, axis=1).max()
            info += f"\nBackground registration: maximum correction relative to midpoint {peak:.2f} px."
        info = "\n".join([info, *longer])
        if worst > 6:
            info = ("WARNING: the camera moves, so locked off fills from the wrong places. Set camera to moving, or "
                    "stabilize the shot first (Track Camera, Stabilize).\n") + info
        return io.NodeOutput(out, valid, cleanup, _gaps(valid), ui=ui.PreviewText(info))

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
                io.Mask.Input("mask", optional=True,
                              tooltip="The area to clean (one mask). A mask the size of the frames is used as "
                                      "it is; a mask the size of the original shot is moved with the track. Leave it "
                                      "unconnected to clean the whole frame, a stabilized canvas's margins included."),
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
            outputs=[io.Image.Output(display_name="frames", tooltip="The shot with the area cleaned on every frame."),
                     io.Mask.Output(display_name="mask", tooltip="Where the frames were cleaned, with its soft edge.")],
        )

    @classmethod
    def execute(cls, frames, exclude_grow, min_frames, grow, feather, percentile, fill_unseen=False, track=None,
                exclude=None, mask=None) -> io.NodeOutput:
        import cv2
        import numpy as np
        longer = _longer(frames.shape[0], exclude=exclude)
        exclude = _frames(exclude, frames.shape[0], "Clean Static Area", "exclude")
        from .camera import _margins, _shifted
        dev = comfy.model_management.get_torch_device()
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        moved = track is not None and (W, H) != (track["width"], track["height"])
        if track is not None and n > len(track["matrices"]):
            raise ValueError("Clean Static Area: the frames have %d frames but the track has only %d. Connect the "
                             "frames the track was measured on (or their stabilized canvas)."
                             % (n, len(track["matrices"])))
        ox, oy = _margins(track, "Clean Static Area")[:2] if moved else (0, 0)

        def to_frames(m2d, t):
            """[h, w] float numpy in shot coordinates -> [H, W] on the frames (moved with the track if needed)."""
            if track is not None and m2d.shape == (track["height"], track["width"]) and moved:
                return cv2.warpPerspective(m2d, _shifted(track, t, ox, oy), (W, H), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT)
            return cv2.resize(m2d, (W, H), interpolation=cv2.INTER_LINEAR) if m2d.shape != (H, W) else m2d

        m0 = mask[0].float().cpu().numpy().astype(np.float32) if mask is not None else np.ones((H, W), np.float32)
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
        progress = _Progress(((exclude is not None) + moved + 1) * n)
        # which frames count for each pixel of the box
        ok = torch.ones((n, bh, bw), dtype=torch.bool)
        if exclude is not None:
            k_ell = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exclude_grow + 1, 2 * exclude_grow + 1))
                     if 0 < exclude_grow <= 32 else None)

            def _ex_one(t):
                e = exclude[min(t, exclude.shape[0] - 1)].float().cpu().numpy().astype(np.float32)
                e = (e > 0.5).astype(np.uint8)
                if exclude_grow > 0:
                    if k_ell is not None:
                        e = cv2.dilate(e, k_ell)
                    else:
                        e = (cv2.distanceTransform(1 - e, cv2.DIST_L2, 5) <= exclude_grow).astype(np.uint8)
                ef = e.astype(np.float32)
                ef = to_frames(ef, t) if track is not None else (cv2.resize(ef, (W, H)) if ef.shape != (H, W) else ef)
                ok[t] = torch.from_numpy(ef[y0:y1, x0:x1] < 0.5)

            _map_pool(_ex_one, range(n), progress)
        if moved:
            # on a canvas with margins, a frame only shows the picture inside its own footprint; Stabilize fills the
            # rest by repeating edge pixels, which would leave streaks in the median along edges that the camera
            # rarely reaches
            ones = np.ones((track["height"], track["width"]), np.float32)
            k3 = np.ones((5, 5), np.uint8)

            def _fp_one(t):
                fp = cv2.erode((to_frames(ones, t) > 0.999).astype(np.uint8), k3)
                ok[t] &= torch.from_numpy(fp[y0:y1, x0:x1] > 0)

            _map_pool(_fp_one, range(n), progress)
        count = ok.sum(0)
        q = percentile / 100.0
        plate = torch.zeros((bh, bw, frames.shape[3]), dtype=torch.float32)
        strip_rows = max(16, min(bh, (64 << 20) // max(1, n * bw * frames.shape[3] * 4)))
        for r in range(0, bh, strip_rows):   # per-pixel quantile over the frames that count, in strips (memory)
            r1 = min(r + strip_rows, bh)
            strip = frames[:, y0 + r:y0 + r1, x0:x1].to(dev).float()
            okr = ok[:, r:r1].to(dev)[..., None]
            strip = torch.where(okr, strip, torch.full_like(strip, float("nan")))
            plate[r:r1] = torch.nanquantile(strip, q, dim=0).nan_to_num(0.0).cpu()
            progress.update(n * r1 // bh - n * r // bh)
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
        return io.NodeOutput(out, full, ui=ui.PreviewText("\n".join([info, *longer])))


def _corners(polygon):
    """'10,10 50,10 50,50' -> [(10, 10), (50, 10), (50, 50)]. Spaces around a comma are fine."""
    pairs = re.sub(r"\s*,\s*", ",", polygon.strip()).split()
    if len(pairs) < 3 or not all(re.fullmatch(r"-?\d+,-?\d+", pair) for pair in pairs):
        raise ValueError("Frame Patch: polygon needs three or more corners, each as x,y in whole pixels with a space "
                         "between them, such as 10,10 50,10 50,50. It is %r." % polygon)
    return [tuple(map(int, pair.split(","))) for pair in pairs]


class FramePatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompFramePatch", display_name="FilmComp: Frame Patch", category=CATEGORY, **REPORTING,
            search_aliases=["filmcomp", "repair frame", "fix one frame", "dust", "scratch", "dead frame", "copy patch"],
            description="Repair one frame from an aligned neighbor. Frame numbers start at zero. "
                        "Bypass or reposition after changing the shot, framing or seed.",
            inputs=[
                io.Image.Input("images", tooltip="The shot with one damaged frame."),
                io.Int.Input("target", default=1, min=0, max=1000000, tooltip="The frame to repair, counted from 0."),
                io.Int.Input("donor", default=0, min=0, max=1000000,
                             tooltip="The frame to copy from, counted from 0. Choose a neighbor that shows the area clean."),
                io.String.Input("polygon", default="10,10 50,10 50,50 10,50",
                                tooltip="Convex outline in pixel coordinates. Enter x,y pairs in perimeter order."),
                io.Float.Input("feather", default=3.0, min=0, max=100, step=0.5,
                               tooltip="Transition width in pixels centered on the outline."),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The shot with the target frame repaired.")],
        )

    @classmethod
    def execute(cls, images, target, donor, polygon, feather) -> io.NodeOutput:
        def unchanged(why):
            return io.NodeOutput(images, ui=ui.PreviewText("WARNING: %s, so nothing was patched." % why))

        last = len(images) - 1
        for name, frame in (("target", target), ("donor", donor)):
            if not 0 <= frame <= last:
                return unchanged("%s is %d, but the last frame is %d" % (name, frame, last))
        if target == donor:
            return unchanged("target and donor are both %d" % target)
        points = _corners(polygon)
        edges = list(zip(points, points[1:] + points[:1]))
        area = sum(x * b - y * a for (x, y), (a, b) in edges)
        if not area:
            raise ValueError("Frame Patch: the polygon has no area.")
        sign = 1 if area > 0 else -1
        h, w = images.shape[1:3]
        x, y = zip(*points)
        pad = math.ceil(feather / 2)
        left, right = max(0, min(x) - pad), min(w, max(x) + pad + 1)
        top, bottom = max(0, min(y) - pad), min(h, max(y) + pad + 1)
        if left >= right or top >= bottom:
            return unchanged("the polygon lies outside the %dx%d frame" % (w, h))
        xx = torch.arange(left, right, device=images.device)[None, :]
        yy = torch.arange(top, bottom, device=images.device)[:, None]
        distance = torch.full((bottom - top, right - left), torch.inf, device=images.device)
        for (x, y), (a, b) in edges:
            dx, dy = a - x, b - y
            if not (dx or dy) or any(sign * (dx * (v - y) - dy * (u - x)) < 0 for u, v in points):
                raise ValueError("Frame Patch: polygon needs the corners of a convex shape, in order around its edge.")
            d = sign * (dx * (yy - y) - dy * (xx - x)) / math.hypot(dx, dy)
            distance = torch.minimum(distance, d)
        alpha = (distance / feather + 0.5).clamp(0, 1) if feather else distance >= 0
        out = images.clone()
        out[target, top:bottom, left:right].lerp_(images[donor, top:bottom, left:right], alpha[..., None].to(images.dtype))
        return io.NodeOutput(out, ui=ui.PreviewText("frame %d patched from frame %d, x %d to %d and y %d to %d"
                                                    % (target, donor, left, right - 1, top, bottom - 1)))


NODES = [TemporalCleanPlate, CleanStaticArea, FramePatch]
