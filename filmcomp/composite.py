"""Replacement Composite: put a re-rendered person into the original footage."""
import math
import re

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui
from .camera import _frame_list
from .ops import (REPORTING, STRETCH, _Progress, _background_flows, _blur, _dilate, _frames, _listed, _longer, _map_pool,
                  _mask_resize, _moving_fill, _resize, _sample, _spans, _stage_moving, _stretch, _track_one_object)

CATEGORY = "FilmComp/Composite"

# Grain is measured after a high-pass (the frame minus its 1.2 px blur), which keeps this share of the strength of the
# noise that Replacement Composite adds. Dividing by it makes the added grain measure the same as the film's.
GRAIN_SHARE = 0.77


def _erode(m, px):
    return 1 - _dilate(1 - m, px)


def _box(x, r):
    """Mean over a (2r+1)^2 window of [N, C, H, W], edges averaged over the valid part only (exact separable pass)."""
    k = 2 * r + 1
    x = F.avg_pool2d(x, (1, k), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(x, (k, 1), stride=1, padding=(r, 0), count_include_pad=False)


def _guided_alpha(guide, mask, radius, eps=1e-3):
    """Snap a coarse person mask to the edges of the image it came from: a color guided filter (He et al.), run at half
    resolution (fast guided filter). guide [B, H, W, 3] in 0..1, mask [B, H, W] -> alpha [B, H, W]. Only the band within
    `radius` of the mask edge changes: deep inside stays 1, far outside stays 0."""
    b, h, w = mask.shape
    I_full = guide.movedim(-1, 1)
    s = 2 if radius >= 4 else 1
    hs, ws = h // s, w // s
    if s > 1:
        Ip = F.interpolate(torch.cat((I_full, mask[:, None]), dim=1), size=(hs, ws), mode="area")
        I, p = Ip[:, :3], Ip[:, 3:4]
    else:
        I, p = I_full, mask[:, None]
    r = max(1, radius // s)
    i0, i1, i2 = I[:, 0:1], I[:, 1:2], I[:, 2:3]
    stats = _box(torch.cat((I, p, I * p, i0 * i0, i0 * i1, i0 * i2, i1 * i1, i1 * i2, i2 * i2), dim=1), r)
    mI, mp, mIp = stats[:, :3], stats[:, 3:4], stats[:, 4:7]
    cov0, cov1, cov2 = mIp[:, 0] - mI[:, 0] * mp[:, 0], mIp[:, 1] - mI[:, 1] * mp[:, 0], mIp[:, 2] - mI[:, 2] * mp[:, 0]
    v00 = stats[:, 7] - mI[:, 0] * mI[:, 0] + eps
    v01 = stats[:, 8] - mI[:, 0] * mI[:, 1]
    v02 = stats[:, 9] - mI[:, 0] * mI[:, 2]
    v11 = stats[:, 10] - mI[:, 1] * mI[:, 1] + eps
    v12 = stats[:, 11] - mI[:, 1] * mI[:, 2]
    v22 = stats[:, 12] - mI[:, 2] * mI[:, 2] + eps
    # Exact closed-form inverse of symmetric positive-definite 3x3 covariance + eps*I (avoids batched LU solve).
    c00 = v11 * v22 - v12 * v12
    c01 = v02 * v12 - v01 * v22
    c02 = v01 * v12 - v02 * v11
    c11 = v00 * v22 - v02 * v02
    c12 = v01 * v02 - v00 * v12
    c22 = v00 * v11 - v01 * v01
    inv_det = 1.0 / (v00 * c00 + v01 * c01 + v02 * c02)
    a0 = (c00 * cov0 + c01 * cov1 + c02 * cov2) * inv_det
    a1 = (c01 * cov0 + c11 * cov1 + c12 * cov2) * inv_det
    a2 = (c02 * cov0 + c12 * cov1 + c22 * cov2) * inv_det
    a = torch.stack((a0, a1, a2), dim=1)
    bb = mp - (a * mI).sum(1, keepdim=True)
    mab = _box(torch.cat((a, bb), dim=1), r)
    if s > 1:
        mab = F.interpolate(mab, size=(h, w), mode="bilinear", align_corners=False)
    return ((mab[:, :3] * I_full).sum(1) + mab[:, 3]).clamp(0, 1)


def _snap_matte(guide, mask, radius, fallback_grow=0):
    """Soft matte of a person from a coarse mask (SAM3 edges sit a few px inside the real edge). Within `radius` of the
    mask edge, each pixel's alpha is where its color lies between the local person color (mean over the eroded mask)
    and the local background color (mean outside the grown mask). Where those two colors are too alike to tell apart,
    the mask itself is used. A guided filter then cleans the result along the image's edges.
    guide [B, H, W, 3], mask [B, H, W] -> alpha [B, H, W]."""
    b, h, w = mask.shape
    m = (mask > 0.5).float()
    fg = _erode(m, 2)
    dil_r = _dilate(m, radius)
    bg = 1 - dil_r
    s = 2
    hs, ws = h // s, w // s
    I_full = guide.movedim(-1, 1)
    small = F.interpolate(torch.cat((I_full, fg[:, None], bg[:, None]), dim=1), size=(hs, ws), mode="area")
    I, fgs, bgs = small[:, :3], small[:, 3:4], small[:, 4:5]
    r = max(2, radius)  # window radius at half resolution = 2 * radius full-res px: reaches both sides of the band
    pooled = _box(torch.cat((fgs, bgs, I * fgs, I * bgs), dim=1), r)
    nf, nb = pooled[:, 0:1], pooled[:, 1:2]
    fm = pooled[:, 2:5] / nf.clamp(min=1e-4)
    bm = pooled[:, 5:8] / nb.clamp(min=1e-4)
    ok_s = ((nf > 0.02) & (nb > 0.02)).float()
    up = F.interpolate(torch.cat((fm, bm, ok_s), dim=1), size=(h, w), mode="bilinear", align_corners=False)
    fm, bm, ok = up[:, :3], up[:, 3:6], up[:, 6]
    d = fm - bm
    den = (d * d).sum(1)
    a_col = (((I_full - bm) * d).sum(1) / den.clamp(min=1e-6)).clamp(0, 1)
    conf = ok * den / (den + 0.06 ** 2)  # colors 0.06 apart (of 1.0) count half
    if fallback_grow:
        fb = dil_r if fallback_grow == radius else _dilate(m, fallback_grow)
    else:
        fb = m
    dil_max = dil_r if fallback_grow <= radius else fb
    est = conf * a_col + (1 - conf) * fb
    est = est * dil_max * (1 - fg) + fg
    alpha = _guided_alpha(guide, est, 4, eps=1e-3)
    return torch.maximum(alpha * dil_max, fg)


BANDS = (1.0, 2.0, 4.0, 8.0)


def _band_split(x):
    """[B, C, H, W] -> list of band-pass layers (finest first) plus the low-pass residual; they sum back to x."""
    layers, prev = [], x
    for sg in BANDS:
        low = _blur(x, sg)
        layers.append(prev - low)
        prev = low
    return layers, prev


def _band_gains(plate, gen, weight, gen_layers=None):
    """Per-frame amplitude gain per band that brings the render's detail energy to the plate's, measured on luma over
    `weight` (background that both show). plate/gen [B, 3, H, W], weight [B, 1, H, W] -> [B, len(BANDS)]."""
    lp, _ = _band_split(0.299 * plate[:, 0:1] + 0.587 * plate[:, 1:2] + 0.114 * plate[:, 2:3])
    if gen_layers is not None:
        lg = [0.299 * layer[:, 0:1] + 0.587 * layer[:, 1:2] + 0.114 * layer[:, 2:3] for layer in gen_layers]
    else:
        lg, _ = _band_split(0.299 * gen[:, 0:1] + 0.587 * gen[:, 1:2] + 0.114 * gen[:, 2:3])
    cnt = weight.sum(dim=(1, 2, 3)).clamp(min=1)
    gains = []
    for bp, bg in zip(lp, lg):
        ep = (bp * bp * weight).sum(dim=(1, 2, 3)) / cnt
        eg = (bg * bg * weight).sum(dim=(1, 2, 3)) / cnt
        gains.append((ep / eg.clamp(min=1e-8)).sqrt().clamp(0.5, 1.1))
    g = torch.stack(gains, 1)
    return torch.where((cnt > 5000)[:, None], g, torch.ones_like(g))


def _drop_flicker(m, slack=16):
    """Keep a mask pixel only if a neighboring frame (grown by `slack` px for motion) has it too. Removes things that
    the detector merges into the person on isolated frames (a spouse touching them every other frame)."""
    n = m.shape[0]
    if n < 3:
        return m
    dev = torch.device(comfy.model_management.get_torch_device())
    if dev.type != "cpu" and m.numel() <= (64 << 20):
        grown = torch.empty(m.shape, dtype=torch.bool, device=dev)
        for s, e in _spans(n):
            grown[s:e] = _dilate(m[s:e].to(dev), slack) > 0
        support = torch.zeros(m.shape, dtype=torch.bool, device=dev)
        support[1:] |= grown[:-1]
        support[:-1] |= grown[1:]
        out = torch.empty_like(m)
        for s, e in _spans(n):
            out[s:e] = (m[s:e].to(dev) * support[s:e].to(m.dtype)).cpu()
        return out
    grown = torch.empty(m.shape, dtype=torch.bool)
    for s, e in _spans(n):
        grown[s:e] = (_dilate(m[s:e].to(dev), slack) > 0).cpu()
    support = torch.zeros(m.shape, dtype=torch.bool)
    support[1:] |= grown[:-1]
    support[:-1] |= grown[1:]
    return m * support.to(m.dtype)


def _touching(g, o):
    """Keep only the connected pieces of the generated-person mask that overlap the original person (dilated a little),
    so the render's other people are dropped (e.g. when 'person' also matches a bystander)."""
    import cv2
    import numpy as np
    out = torch.zeros_like(g, device="cpu")
    near = (_dilate(o, 8) > 0).cpu().numpy()
    gn = (g > 0.5).cpu().numpy().astype(np.uint8)
    b = gn.shape[0]

    def _one(t):
        k, lab = cv2.connectedComponents(gn[t], connectivity=8)
        if k <= 1:
            return
        if k == 2:
            if not near[t].any() or bool((near[t] & (lab == 1)).any()):
                out[t] = torch.from_numpy((lab == 1).astype(np.float32))
            return
        keep = np.unique(lab[near[t] & (lab > 0)])
        if not near[t].any():  # the original mask dropped out this frame: keep the largest piece, not nothing
            keep = np.array([1 + int(np.argmax(np.bincount(lab.reshape(-1), minlength=k)[1:]))])
        if len(keep):
            lut = np.zeros(k, dtype=np.float32)
            lut[keep] = 1.0
            out[t] = torch.from_numpy(lut[lab])

    _map_pool(_one, range(b))
    return out


def _own_props(pr, o, others):
    """Props mask without the pieces that other people hold: a connected piece is kept if it touches the original
    person, or touches nobody; pieces touching only other people are dropped.
    All [B, H, W] 0/1 -> [B, H, W] on the CPU."""
    import cv2
    import numpy as np
    mine = (_dilate(o, 16) > 0).cpu().numpy()
    theirs = (_dilate(others, 16) > 0).cpu().numpy()
    pn = (pr > 0.5).cpu().numpy().astype(np.uint8)
    out = torch.zeros_like(pr, device="cpu")
    b = pn.shape[0]

    def _one(t):
        k, lab = cv2.connectedComponents(pn[t], connectivity=8)
        if k <= 1:
            return
        drop = np.setdiff1d(np.unique(lab[theirs[t] & (lab > 0)]), np.unique(lab[mine[t] & (lab > 0)]))
        lut = np.ones(k, dtype=np.float32)
        lut[0] = 0.0
        if len(drop):
            lut[drop] = 0.0
        out[t] = torch.from_numpy(lut[lab])

    _map_pool(_one, range(b))
    return out


def _temporal_max(m, radius):
    """Exact max over +-radius frames along dim 0 of [N, H, W], without transposing."""
    n = m.shape[0]
    if radius <= 0 or n <= 1:
        return m
    if radius >= n - 1:
        return m.amax(0, keepdim=True).expand_as(m).clone()
    x = m.clone()
    cur, rem = 0, radius
    while rem > 0:
        step = min(2 * cur + 1, rem)
        nxt = x.clone()
        nxt[step:] = torch.maximum(nxt[step:], x[:-step])
        nxt[:-step] = torch.maximum(nxt[:-step], x[step:])
        x = nxt
        cur += step
        rem -= step
    return x


def _temporal_min(m, radius):
    """Exact min over +-radius frames along dim 0 of [N, H, W], without transposing."""
    n = m.shape[0]
    if radius <= 0 or n <= 1:
        return m
    if radius >= n - 1:
        return m.amin(0, keepdim=True).expand_as(m).clone()
    x = m.clone()
    cur, rem = 0, radius
    while rem > 0:
        step = min(2 * cur + 1, rem)
        nxt = x.clone()
        nxt[step:] = torch.minimum(nxt[step:], x[:-step])
        nxt[:-step] = torch.minimum(nxt[:-step], x[step:])
        x = nxt
        cur += step
        rem -= step
    return x


def _temporal_close(m, radius):
    """Max then min over +-radius frames: fills one-off dropouts and holes without dilating a moving edge."""
    if radius <= 0 or m.shape[0] <= 1:
        return m
    return _temporal_min(_temporal_max(m, radius), radius)


def _time_smooth(x, weight, sigma):
    """Weighted gaussian smoothing over the first (time) axis. x [n, ...], weight broadcastable to x."""
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * sigma * sigma))
    n = x.shape[0]
    xw = x * weight
    num = torch.zeros_like(xw)
    den = torch.zeros_like(weight)
    for j, kj in zip(range(-r, r + 1), k.tolist()):
        lo, hi = max(0, -j), min(n, n - j)
        if lo >= hi:
            continue
        num[lo:hi].add_(xw[lo + j:hi + j], alpha=kj)
        den[lo:hi].add_(weight[lo + j:hi + j], alpha=kj)
    return num / den.clamp(min=1e-6)


def _smoothed_match(original, generated, hard_all, newp_all, om, gm, pm, exclude_mask, n, h, w, matte, color_match,
                    local_match, sigma, dev, progress=None):
    """Measure the color match (mean and contrast on the ring around the person) and the local tone match (low-pass
    difference on background that both show) for every frame at quarter resolution, and smooth both over time so the
    person's brightness doesn't pump as the background around them changes. -> dict for _apply_match."""
    hq, wq = max(1, h // 4), max(1, w // 4)
    q = lambda m: F.adaptive_max_pool2d(m[:, None].float(), (hq, wq))[:, 0]  # noqa: E731
    mp, mg, sp, sg, cnts = [], [], [], [], []
    fnum, fden = [], []
    for s, e in _spans(n, progress):
        plate = F.interpolate(original[s:e, ..., :3].to(dev).float().movedim(-1, 1), size=(hq, wq), mode="area")
        gen = F.interpolate(generated[s:e, ..., :3].to(dev).float().movedim(-1, 1), size=(hq, wq), mode="area")
        hard = q(hard_all[s:e].to(dev))
        newp = q(newp_all[s:e].to(dev))
        ex = None
        if exclude_mask is not None and matte == "per frame":
            ex = (_mask_resize(exclude_mask[s:e].float(), hq, wq).to(dev) > 0.5).float() * (1 - _dilate(newp, 1))
        people = torch.maximum(torch.maximum(q(om[s:e].to(dev)), q(gm[s:e].to(dev))), q(pm[s:e].to(dev)))
        if ex is not None:
            people = torch.maximum(people, ex)
        wbg = (1 - (_dilate(people, 2) > 0).float())[:, None]
        ring = (_dilate(hard, 12) - hard).clamp(0, 1)[:, None]
        if ex is not None:
            ring = ring * (1 - ex[:, None])
        if matte == "full frame":
            ring = wbg
        c = ring.sum(dim=(2, 3)).clamp(min=1)
        m_p = (plate * ring).sum(dim=(2, 3)) / c
        m_g = (gen * ring).sum(dim=(2, 3)) / c
        s_p = (((plate - m_p[..., None, None]) ** 2) * ring).sum(dim=(2, 3)).div(c).sqrt()
        s_g = (((gen - m_g[..., None, None]) ** 2) * ring).sum(dim=(2, 3)).div(c).sqrt()
        mp.append(m_p.cpu())
        mg.append(m_g.cpu())
        sp.append(s_p.cpu())
        sg.append(s_g.cpu())
        cnts.append(c.cpu())
        if local_match > 0 and matte == "per frame":
            g2 = gen
            if color_match:
                gain = (s_p / s_g.clamp(min=1e-4)).clamp(0.7, 1.4)
                g2 = ((gen - m_g[..., None, None]) * gain[..., None, None] + m_p[..., None, None]).clamp(0, 1)
            b_fg = _blur(torch.cat(((plate - g2) * wbg, wbg), dim=1), local_match / 4.0).half().cpu()
            fnum.append(b_fg[:, :3])
            fden.append(b_fg[:, 3:4])
    out = {}
    cnt = torch.cat(cnts)
    if color_match:
        out["mp"], out["mg"] = _time_smooth(torch.cat(mp), cnt, sigma), _time_smooth(torch.cat(mg), cnt, sigma)
        out["sp"], out["sg"] = _time_smooth(torch.cat(sp), cnt, sigma), _time_smooth(torch.cat(sg), cnt, sigma)
    if fnum:
        num, den = torch.cat(fnum).float(), torch.cat(fden).float()
        # weighted by how much background each pixel was measured on
        num = _time_smooth(num / den.clamp(min=1e-3), den, sigma)
        out["field"] = num.half()
    return out


def _apply_match(gen, match, s, e, h, w, dev):
    """Apply _smoothed_match's color match and local field to frames s..e of the render. gen [B, H, W, 3]."""
    if "mp" in match:
        mp, mg = match["mp"][s:e].to(dev), match["mg"][s:e].to(dev)
        gain = (match["sp"][s:e].to(dev) / match["sg"][s:e].to(dev).clamp(min=1e-4)).clamp(0.7, 1.4)
        gen = ((gen - mg[:, None, None]) * gain[:, None, None] + mp[:, None, None]).clamp(0, 1)
    if "field" in match:
        f = F.interpolate(match["field"][s:e].to(dev).float(), size=(h, w), mode="bilinear", align_corners=False)
        gen = (gen + f.movedim(1, -1)).clamp(0, 1)
    return gen


def _align_to(gen, a_src, a_dst, state, max_shift=24.0):
    """Shift and scale frames so the object in a_src (its matte in `gen`) lands on the one in a_dst: per frame, the
    centroid offset and the size ratio (sqrt of the area ratio) of the two mattes, smoothed over time with `state`
    (carried between batches). gen [B, H, W, 3], mattes [B, H, W] -> (aligned gen, state)."""
    b, h, w = a_src.shape
    yy = torch.arange(h, device=gen.device, dtype=torch.float32)[:, None]
    xx = torch.arange(w, device=gen.device, dtype=torch.float32)[None]
    out = gen.clone()
    for i in range(b):
        ws, wd = (a_src[i] > 0.5).float(), (a_dst[i] > 0.5).float()
        ns, nd = float(ws.sum()), float(wd.sum())
        if ns > 500 and nd > 500:
            cs = ((ws * xx).sum() / ns, (ws * yy).sum() / ns)
            cd = ((wd * xx).sum() / nd, (wd * yy).sum() / nd)
            sc = max(0.9, min(1.1, math.sqrt(nd / ns)))
            m = torch.tensor([float(cs[0]), float(cs[1]), float(cd[0]), float(cd[1]), sc])
            if abs(float(m[2] - m[0])) > max_shift or abs(float(m[3] - m[1])) > max_shift:
                m = None  # a bad matte this frame: keep the previous alignment
            if m is not None:
                state = m if state is None else 0.6 * state + 0.4 * m
        if state is None:
            continue
        sx, sy, dx, dy, sc = [float(v) for v in state]
        # output pixel (x, y) takes the paste at the source head's frame: src = s_c + (p - d_c) / scale
        px = sx + (xx.expand(h, w) - dx) / sc
        py = sy + (yy.expand(h, w) - dy) / sc
        out[i] = _sample(gen[i].movedim(-1, 0)[None], px, py, "bilinear")[0].movedim(0, -1)
    return out, state


def _ranges(text):
    """'12-19, 47' -> [(12, 19), (47, 47)]. En dashes work too, so that frames can be pasted from a report or a
    document."""
    ranges = []
    for item in text.split(","):
        found = re.fullmatch(r"\s*(\d+)\s*(?:[-\u2010-\u2015\u2212]\s*(\d+)\s*)?", item)
        if not found or int(found[2] or found[1]) < int(found[1]):
            raise ValueError("holdout_frames needs frames and ranges such as 12-19, 47, counted from 0, each ending at or "
                             "after its start. It has %r." % item.strip())
        ranges.append((int(found[1]), int(found[2] or found[1])))
    return ranges


def _holdout_weights(n, ranges, fade):
    """Fade to the original outside each inclusive holdout. Adjacent fades take the minimum."""
    frames = torch.arange(n, dtype=torch.float32)
    weights = torch.ones(n)
    for start, end in _ranges(ranges):
        if start >= n:
            continue
        distance = torch.maximum(start - frames, frames - min(end, n - 1))
        weights = torch.minimum(weights, (distance / (fade + 1)).clamp(0, 1))
    return weights


def _holdout_error(ranges):
    """Why holdout_frames can't be read, or None. A linked value isn't known until the node runs."""
    try:
        if isinstance(ranges, str) and ranges.strip():
            _ranges(ranges)
    except ValueError as exc:
        return str(exc)


def _past_the_end(n, ranges):
    """A report line for holdouts that start after the last frame, or nothing."""
    past = ["%d" % a if a == b else "%d-%d" % (a, b) for a, b in _ranges(ranges) if a >= n] if ranges.strip() else []
    return "WARNING: holdout_frames %s %s past the end. The last frame is %d.\n" % (
        _listed(past), "is" if len(past) == 1 else "are", n - 1) if past else ""


def _missing(original, new):
    """Frames where the original person is in view but the new one isn't. Frames with less than a quarter of the
    original's usual size don't count, because two people never leave the picture on exactly the same frame."""
    size, here = original.flatten(1).sum(1, dtype=torch.int64), new.flatten(1).any(1)
    if not bool(size.any()):
        return []
    return torch.nonzero((size >= 0.25 * size[size > 0].float().median()) & ~here).flatten().tolist()


class ReplacementComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompReplacementComposite",
            display_name="FilmComp: Replacement Composite",
            search_aliases=["filmcomp", "composite", "replace person", "color match", "matte", "merge", "comp"],
            category=CATEGORY,
            **REPORTING,
            description="Pastes only the replaced person from a character-replacement render back onto the original footage: "
                        "the original person's mask plus the new person's mask (limited to the area around the original "
                        "person, so other people in the generated frame are ignored), grown and feathered. The generated "
                        "layer is color-matched to the footage in a ring around the person, and given the footage's "
                        "grain when grain is above 0.",
            inputs=[
                io.Image.Input("original", tooltip="The source footage at full resolution."),
                io.Image.Input("generated", tooltip="The replacement render; resized to the original if smaller."),
                io.Mask.Input("original_mask", tooltip="The person being replaced, in the original (SAM3 track)."),
                io.Mask.Input("generated_mask", optional=True,
                              tooltip="The new person in the generated video (SAM3 'person' is the reliable prompt; 'man' can "
                                      "miss most of the body). Only pieces touching the original person, within "
                                      "search_radius, are used, so bystanders are ignored."),
                io.Mask.Input("original_props_mask", optional=True,
                              tooltip="Objects the original person holds or wears (SAM3 'bottle', 'bag', ...). Without it "
                                      "they stay visible from the footage next to the new person's copy. Only the parts "
                                      "within search_radius of the original person are used."),
                io.Mask.Input("exclude_mask", optional=True,
                              tooltip="Other people in the original (e.g. Pick Tracked Person's 'others' from a SAM3 "
                                      "'person' track). They always stay the real footage, except where the new person "
                                      "covers them."),
                io.Image.Input("clean_plate", optional=True,
                               tooltip="The footage with the original person removed (Temporal Clean Plate). Wherever "
                                       "the original person stood but the new one doesn't, this is shown instead of the "
                                       "render's background (needs edge: snap to the render)."),
                io.Mask.Input("clean_plate_valid", optional=True,
                              tooltip="Where the clean plate is real (Temporal Clean Plate's valid output); elsewhere "
                                      "the render is used."),
                io.Int.Input("local_match", default=32, min=0, max=256, advanced=True,
                             tooltip="Local tone match (blur radius, px): the render is corrected toward the footage by "
                                     "their smoothed difference on the background both show, so the band around the "
                                     "person blends in. 0 = off."),
                io.Int.Input("original_grow", default=6, min=0, max=128, advanced=True,
                             tooltip="Extra growth of the area only the original person covered, beyond the feather "
                                     "(which is always kept outside them so they can't show through the soft edge). The "
                                     "new person's mask uses grow."),
                io.Int.Input("grow", default=12, min=0, max=128, tooltip="Pixels the combined mask is grown, at the "
                                                                         "original resolution."),
                io.Int.Input("feather", default=10, min=0, max=128, tooltip="Edge softness (gaussian sigma, pixels)."),
                io.Int.Input("search_radius", default=160, min=0, max=1024,
                             tooltip="How far around the original person the generated person's mask may reach (the new "
                                     "person can be taller or wider). Generated-mask pixels further away are ignored."),
                io.Combo.Input("matte", options=["per frame", "whole shot", "full frame"], default="per frame",
                               tooltip="per frame: the cutout follows the person frame by frame. whole shot: one fixed area (every frame's mask combined) for the whole shot, so no "
                                       "cutout edge moves over the background. Best for close-ups, where the person sweeps "
                                       "through much of the frame and the background is soft. full frame: the whole render, "
                                       "no cutout at all (still color-matched to the footage)."),
                io.Int.Input("temporal_radius", default=1, min=0, max=8,
                             tooltip="Each frame's mask also covers its neighbors' (+-frames), hiding mask flicker."),
                io.Boolean.Input("snap_paste", default=False, advanced=True,
                                 tooltip="For a paste without generated_mask (head render): cut the pasted frames along "
                                         "their own outline of the masked part together with the outline underneath "
                                         "(original_mask snapped in `generated` and in `original`), instead of a grown, "
                                         "feathered mask. Everything inside comes from "
                                         "the paste alone (no doubled features from blending two renders) and its own "
                                         "background stays out (no ring). Uses edge_radius and edge_blur."),
                io.Int.Input("shrink", default=0, min=0, max=128, advanced=True,
                             tooltip="For a paste without generated_mask: with snap_paste, cut this many px inside the "
                                     "paste's own outline (its outermost rim stays out). Otherwise shrink the "
                                     "original_mask by this many px first, so the blend happens inside it. Use it when "
                                     "the pasted frames have a different background (a separate render): the outline "
                                     "then stays from the frames underneath and no ring of other background shows."),
                io.Float.Input("tone_lock", default=0.0, min=0.0, max=32.0, step=0.5, advanced=True,
                               tooltip="For a detail pass (no generated_mask): take only the fine detail from the "
                                       "refined frames and keep the broad light and shading of `original` (blur "
                                       "sigma, px, separating the two). A refine re-renders the face every frame and "
                                       "its brightness drifts, which flickers; the composite underneath follows the "
                                       "film's light. 0 = off; ~6 for a face about 200 px tall."),
                io.Int.Input("match_smoothing", default=4, min=0, max=24, advanced=True,
                             tooltip="The color and tone match is measured on the background around the person, which "
                                     "changes as they and others move; smoothing it over this many frames (gaussian "
                                     "sigma) stops the person's brightness pumping from frame to frame. 0 = per frame."),
                io.Boolean.Input("color_match", default=True,
                                 tooltip="Match the generated layer's per-channel mean/contrast to the plate in a ring "
                                         "around the person, where both show the same background."),
                io.Float.Input("grain", default=0.0, min=0.0, max=3.0, step=0.05,
                               tooltip="Grain added to the generated layer. 0 = none, for Film Grain Match to add at "
                                       "the end. 1.0 matches the footage's measured grain: use it when Film Grain "
                                       "Match doesn't run after this node."),
                io.Combo.Input("edge", options=["snap to the render", "grow and feather"], default="snap to the render",
                               tooltip="How the new person's outline is cut from the render (needs generated_mask; per "
                                       "frame matte). snap to the render: the mask is snapped to his real edges in the "
                                       "render (guided filter), so the footage runs right up to his hair and clothes. "
                                       "grow and feather: the mask grown by `grow` and blurred by `feather`. Where the "
                                       "original person stood, the area is always grown and feathered so they can't show."),
                io.Float.Input("edge_blur", default=1.0, min=0.0, max=8.0, step=0.25, advanced=True,
                               tooltip="snap to the render: softness of the new person's outline (gaussian sigma, px). "
                                       "Old film edges are soft; raise it if the outline looks cut out."),
                io.Int.Input("edge_radius", default=12, min=2, max=64, advanced=True,
                             tooltip="snap to the render: how far (px) the outline may move from SAM3's mask to the edge "
                                     "in the render."),
                io.Boolean.Input("remnant_cleanup", default=True,
                                 tooltip="Renders sometimes keep bits of the original person around the new one (a strand "
                                         "of hair, a sliver of the old outline): render pixels where the original person "
                                         "stood that still match the footage there. These are filled from the render's "
                                         "own background next to them (needs edge: snap to the render)."),
                io.Mask.Input("limit_mask", optional=True,
                              tooltip="The paste never reaches outside this mask (snapped to the edges in `original`). "
                                      "For a detail pass: the new person's mask from the render, so the refined crop "
                                      "can't replace the background around his head."),
                io.Combo.Input("revealed_background", options=["render", "footage"], default="render", optional=True,
                               tooltip="What shows where the original person stood but the new one doesn't. render: "
                                       "the render's own background, which differs a little from the footage in "
                                       "texture and moves with the person, so it can read as an outline. footage: "
                                       "the footage's real background, brought in from the frames before and after "
                                       "along the camera's motion (optical flow; works for pans and tracking shots; "
                                       "needs edge: snap to the render). Background never uncovered within "
                                       "reveal_search frames stays the render's."),
                io.Int.Input("reveal_search", default=48, min=1, max=96, optional=True, advanced=True,
                             tooltip="revealed_background footage: how many frames before and after are searched "
                                     "for each covered pixel."),
                io.Int.Input("reveal_frames", default=2, min=1, max=8, optional=True, advanced=True,
                             tooltip="revealed_background footage: frames averaged per pixel (the grain this "
                                     "removes is added back). 1 is the sharpest, but its grain stays frozen while "
                                     "the pixel is covered."),
                io.Float.Input("black_match", default=0.0, min=0.0, max=1.0, step=0.05, optional=True, advanced=True,
                               tooltip="Brings the new person's darkest tones (hair, dark clothes) to the footage's "
                                       "black level and tint around them. Renders often have lifted, neutral blacks "
                                       "where film has deep, warm ones, which makes the person look pasted in. Only "
                                       "shadows change. 0 = off, 1 = full match (needs generated_mask)."),
                io.Boolean.Input("detail_match", default=True,
                                 tooltip="Match the render's sharpness to the footage, band by band (fine to coarse "
                                         "detail), measured on background both show. Renders and upscalers are crisper "
                                         "than old film, so an unmatched person looks cut out."),
                io.Float.Input("soften", default=0.0, min=0.0, max=3.0, step=0.1, advanced=True,
                               tooltip="Extra blur (gaussian sigma, px) on the render before it goes in, for footage softer "
                                       "than detail_match reaches (old film, defocus)."),
                io.Boolean.Input("single_person", default=True, advanced=True,
                                 tooltip="Keep the original-person mask to one tracked person (the piece continuing from the "
                                         "previous frame), so a bystander the detector tags for a few frames isn't swapped."),
                io.Int.Input("seed", default=0, min=0, max=2**31 - 1, advanced=True,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the added grain."),
                io.String.Input("holdout_frames", optional=True, default="",
                                tooltip="Keep the original on these frames, counted from 0, "
                                        "for example 12-19, 47. Leave empty to paste throughout."),
                io.Int.Input("holdout_fade", optional=True, default=2, min=0, max=60, advanced=True,
                             tooltip="Number of transition frames on either side of each holdout."),
            ],
            outputs=[io.Image.Output(display_name="composite", tooltip="The footage with the new person in it."),
                     io.Mask.Output(display_name="mask", tooltip="The soft matte of what was pasted, per frame.")],
        )

    @classmethod
    def validate_inputs(cls, holdout_frames=""):
        return _holdout_error(holdout_frames) or True

    @classmethod
    def execute(cls, original, generated, original_mask, grow, feather, search_radius, temporal_radius, color_match,
                grain, matte="per frame", single_person=True, seed=0, generated_mask=None,
                original_props_mask=None, exclude_mask=None, original_grow=6, local_match=32,
                edge="snap to the render", edge_radius=12, detail_match=True, soften=0.0, remnant_cleanup=True, edge_blur=1.0, clean_plate=None,
                clean_plate_valid=None, revealed_background="render", reveal_search=48, reveal_frames=2,
                black_match=0.0, limit_mask=None, match_smoothing=4, tone_lock=0.0, shrink=0, snap_paste=False,
                holdout_frames="", holdout_fade=2) -> io.NodeOutput:
        n = min(original.shape[0], generated.shape[0])
        weights = _holdout_weights(n, holdout_frames, holdout_fade) if holdout_frames.strip() else None
        node = "Replacement Composite"
        longer = _longer(max(original.shape[0], generated.shape[0]), original_mask=original_mask,
                         generated_mask=generated_mask, original_props_mask=original_props_mask,
                         exclude_mask=exclude_mask, limit_mask=limit_mask, clean_plate=clean_plate,
                         clean_plate_valid=clean_plate_valid)
        original_mask = _frames(original_mask, n, node, "original_mask")
        generated_mask = _frames(generated_mask, n, node, "generated_mask")
        original_props_mask = _frames(original_props_mask, n, node, "original_props_mask")
        exclude_mask = _frames(exclude_mask, n, node, "exclude_mask")
        limit_mask = _frames(limit_mask, n, node, "limit_mask")
        clean_plate = _frames(clean_plate, n, node, "clean_plate")
        clean_plate_valid = _frames(clean_plate_valid, n, node, "clean_plate_valid")
        h, w = original.shape[1], original.shape[2]
        dev = comfy.model_management.get_torch_device()
        gen_g = torch.Generator(device=dev).manual_seed(seed)
        snap = edge == "snap to the render" and generated_mask is not None and matte == "per frame"
        reveal = snap and revealed_background == "footage" and clean_plate is None and n > 1
        smoothed = match_smoothing > 0 and (color_match or (local_match > 0 and matte == "per frame"))
        # in steps of about the same time: per frame, one each to follow the person, build the masks and measure the
        # match, 3 to composite, and 20 to find the footage's background, after its 2 * (n - 1) flows
        progress = _Progress((single_person + 1 + smoothed + 3) * n + reveal * (2 * (n - 1) + 20 * n))

        om = _mask_resize(original_mask[:n].float(), h, w)
        om = (om > 0.5).float()
        if single_person:
            om = _track_one_object(om, progress)
            om = _drop_flicker(om)
        if generated_mask is not None:
            gm = (_mask_resize(generated_mask[:n].float(), h, w) > 0.5).float()
        else:
            gm = torch.zeros_like(om)
        if original_props_mask is not None:
            pm = (_mask_resize(original_props_mask[:n].float(), h, w) > 0.5).float()
        else:
            pm = torch.zeros_like(om)

        out = torch.empty((n, h, w, 3), dtype=original.dtype)
        soft_all = torch.empty((n, h, w), dtype=torch.float32)
        # whole-shot masks are kept as uint8 0/1 (a quarter of float32: a 1080p shot is ~0.5 GB each, not 2 GB)
        hard_all = torch.empty((n, h, w), dtype=torch.uint8)
        cover_all = torch.empty((n, h, w), dtype=torch.uint8)
        newp_all = torch.zeros((n, h, w), dtype=torch.uint8)  # the new person (SAM3), near the original
        busy_all = torch.zeros((n, h, w), dtype=torch.bool) if reveal else None
        om_u8 = (om > 0.5).to(torch.uint8)
        gm_u8 = (gm > 0.5).to(torch.uint8) if generated_mask is not None else gm.to(torch.uint8)
        if torch.device(dev).type != "cpu" and om_u8.numel() <= (64 << 20):
            om = _temporal_close(om_u8.to(dev), temporal_radius).cpu()
            gm = _temporal_close(gm_u8.to(dev), min(1, temporal_radius)).cpu() if generated_mask is not None else gm_u8
        else:
            om = _temporal_close(om_u8, temporal_radius)
            gm = _temporal_close(gm_u8, min(1, temporal_radius)) if generated_mask is not None else gm_u8
        pm = (pm > 0.5).to(torch.uint8)
        need_region = generated_mask is not None or original_props_mask is not None
        for s, e in _spans(n, progress):
            o, g, pr = om[s:e].to(dev).float(), gm[s:e].to(dev).float(), pm[s:e].to(dev).float()
            if generated_mask is not None:
                g = _touching(g, o).to(dev)
            region = _dilate(o, search_radius) if need_region else None
            if generated_mask is not None:
                g = g * region
            if original_props_mask is not None and exclude_mask is not None and bool(pr.any()):
                # props that other people hold (their own sandwich or bottle) keep the footage's pixels
                pr = _own_props(pr, o, (_mask_resize(exclude_mask[s:e].float(), h, w).to(dev) > 0.5).float()).to(dev)
                pm[s:e] = (pr > 0.5).to(torch.uint8).cpu()
            # the original person must be fully covered: put the whole feather outside them, so none of them shows
            # through the soft edge
            orig_grow = original_grow + (2 * feather if generated_mask is not None else 0)  # replacement only, not the detail paste
            if shrink > 0 and generated_mask is None and not snap_paste:
                o = _erode(o, int(shrink))
            base = torch.maximum(o, pr * region) if original_props_mask is not None else o
            cover = _dilate(base, orig_grow)
            cover_all[s:e] = ((base if snap else cover) > 0.5).to(torch.uint8).cpu()
            hard_all[s:e] = (torch.maximum(cover, _dilate(g, grow)) > 0.5).to(torch.uint8).cpu()
            newp_all[s:e] = (g > 0.5).to(torch.uint8).cpu()
            if reveal:
                # where other frames can't be used as background: the original person and their props (well clear
                # of hair and soft edges), and other people
                b = _dilate(base, original_grow + 2 * feather + 12)
                if exclude_mask is not None:
                    others = (_mask_resize(exclude_mask[s:e].float(), h, w).to(dev) > 0.5).float()
                    b = torch.maximum(b, _dilate(others, 8))
                busy_all[s:e] = (b > 0.5).cpu()
        if matte == "whole shot":
            hard_all = hard_all.amax(0, keepdim=True).expand(n, -1, -1).contiguous()
        elif matte == "full frame":
            hard_all = torch.ones_like(hard_all)

        match = None
        if smoothed:
            match = _smoothed_match(original, generated, hard_all, newp_all, om, gm, pm, exclude_mask, n, h, w, matte,
                                    color_match, local_match, int(match_smoothing), dev, progress)
        stats, band_state, band_log, rem_log = [], None, [], []
        align_state = None
        black_state, black_log = None, []
        flows = _background_flows(original, busy_all, n, h, w, dev, progress) if reveal else None
        orig_dev, busy_dev = _stage_moving(original, busy_all, n, dev) if reveal else (None, None)
        rev_got = rev_need = 0
        for s, e in _spans(n):
            plate = original[s:e, ..., :3].to(dev).float()
            gen = _resize(generated[s:e, ..., :3], h, w).to(dev).float()
            hard = hard_all[s:e].to(dev).float()
            newp = newp_all[s:e].to(dev).float()
            if snap:
                # the original person's real outline in the footage (hair included), so only what they actually
                # cover is replaced: fully inside it, then a short soft fall-off over pure background
                ca = _snap_matte(plate, cover_all[s:e].to(dev).float(), edge_radius, fallback_grow=original_grow)
                hard_c = _dilate((ca > 0.2).float(), 1)  # weaker partial pixels are covered by the fall-off
                cover_soft = (torch.maximum(hard_c, _blur(_dilate(hard_c, feather)[:, None], feather / 2)[:, 0].clamp(0, 1))
                              if feather else hard_c)
                alpha = _snap_matte(gen, newp, edge_radius)
                alpha = _blur(alpha[:, None], float(edge_blur))[:, 0].clamp(0, 1) if edge_blur > 0 else alpha
                soft = torch.maximum(cover_soft, alpha)
            elif snap_paste and generated_mask is None:
                # the paste's own outline of the masked part (snapped to the edges in the pasted frames), together
                # with the outline underneath (snapped in `original`), so neither outline is left showing where the
                # two differ (e.g. two renders of the same head with slightly different hair)
                hm = (hard > 0.5).float()
                ap = _snap_matte(plate, hm, edge_radius)
                # two renders of the same head sit a few px apart: shift and scale the paste so its head lands on the
                # head underneath (centroid and size of the two snapped mattes, smoothed over time), then cut it
                gen, align_state = _align_to(gen, _snap_matte(gen, hm, edge_radius), ap, align_state)
                soft = _snap_matte(gen, hm, edge_radius)
                if shrink > 0:
                    # cut a little inside the paste's own outline: its outermost rim (renders draw a thin line along
                    # hair) stays out, and the aligned outline underneath shows there instead
                    soft = _erode(soft, int(shrink))
                soft = _blur(soft[:, None], float(edge_blur))[:, 0].clamp(0, 1) if edge_blur > 0 else soft
            else:
                soft = _blur(hard[:, None], feather)[:, 0].clamp(0, 1) if feather else hard
            if limit_mask is not None:
                lim = (_mask_resize(limit_mask[s:e].float(), h, w).to(dev) > 0.5).float()
                soft = soft * _blur(_snap_matte(plate, lim, edge_radius)[:, None], 1.0)[:, 0].clamp(0, 1)
            ex = None
            if exclude_mask is not None and matte == "per frame":
                ex = (_mask_resize(exclude_mask[s:e].float(), h, w).to(dev) > 0.5).float()
                mine = torch.maximum(_dilate(newp, 4), alpha) if snap else _dilate(newp, 4)
                ex = ex * (1 - mine)  # where the new person overlaps other people, keep the new person
                ex = _blur(ex[:, None], 2.0)[:, 0].clamp(0, 1)
                soft = soft * (1 - ex)
            if snap and remnant_cleanup:
                # the original person's pixels reproduced by the render, outside the new person: fill them from the
                # render's background around them (normalized convolution: fine scale first, coarser where it's empty)
                alpha_low = (alpha < 0.05).float()
                region = _dilate(om[s:e].to(dev).float(), 6) * alpha_low
                if ex is not None:
                    region = region * (ex < 0.05).float()
                diff_m = (gen - plate).abs().mean(-1)[:, None]
                d = F.avg_pool2d(F.avg_pool2d(diff_m, (1, 5), 1, (0, 2)), (5, 1), 1, (2, 0))[:, 0]
                rem = _dilate(region * (d < 0.035).float(), 2) * alpha_low
                rem_sum = float(rem.sum())
                if rem_sum > 0:
                    okw = ((1 - rem) * alpha_low)[:, None]
                    g4 = gen.movedim(-1, 1)
                    gw = torch.cat((g4 * okw, okw), dim=1)
                    fill, have = torch.zeros_like(g4), torch.zeros_like(okw)
                    for sg in (3.0, 8.0, 20.0):
                        b_gw = _blur(gw, sg)
                        num, den = b_gw[:, :3], b_gw[:, 3:4]
                        use = (den > 0.15).float() * (1 - have)
                        fill = fill + use * num / den.clamp(min=1e-4)
                        have = have + use
                    rs = _blur(rem[:, None], 1.0)[:, 0].clamp(0, 1)[..., None] * have.movedim(1, -1)
                    gen = gen * (1 - rs) + fill.movedim(1, -1) * rs
                rem_log.append(rem_sum / (e - s))
            # background that both show: away from either person and from other people
            people = torch.maximum(torch.maximum(om[s:e].to(dev), gm[s:e].to(dev)), pm[s:e].to(dev)).float()
            if ex is not None:
                people = torch.maximum(people, (ex > 0.05).float())
            wbg = (1 - (_dilate(people, 8) > 0).float())[:, None]
            need_dil48 = ((match is None and color_match and matte != "full frame")
                          or (black_match > 0 and generated_mask is not None))
            dil_hard48 = _dilate(hard, 48) if need_dil48 else None
            if match is not None:
                gen = _apply_match(gen, match, s, e, h, w, dev)
            elif color_match:
                # ring: background just outside the person, present in both plate and render
                if matte == "full frame":
                    ring = wbg.movedim(1, -1)
                else:
                    ring = (dil_hard48 - hard).clamp(0, 1)[..., None]
                    if ex is not None:
                        ring = ring * (1 - (ex > 0.05).float())[..., None]
                cnt = ring.sum(dim=(1, 2)).clamp(min=1)
                mp = (plate * ring).sum(dim=(1, 2)) / cnt
                mg = (gen * ring).sum(dim=(1, 2)) / cnt
                sp = (((plate - mp[:, None, None]) ** 2) * ring).sum(dim=(1, 2)).div(cnt).sqrt()
                sg = (((gen - mg[:, None, None]) ** 2) * ring).sum(dim=(1, 2)).div(cnt).sqrt()
                gain = (sp / sg.clamp(min=1e-4)).clamp(0.7, 1.4)
                gen = ((gen - mg[:, None, None]) * gain[:, None, None] + mp[:, None, None]).clamp(0, 1)
            if match is None and local_match > 0 and matte == "per frame":
                diff = (plate - gen).movedim(-1, 1) * wbg
                b_dw = _blur(torch.cat((diff, wbg), dim=1), float(local_match))
                gen = (gen + (b_dw[:, :3] / b_dw[:, 3:4].clamp(min=1e-3)).movedim(1, -1)).clamp(0, 1)
            if tone_lock > 0 and generated_mask is None:
                # frequency split: broad light and shading from the frames underneath (stable, film-matched), only
                # the fine detail from the refine
                gen = (gen + _blur((plate - gen).movedim(-1, 1), float(tone_lock)).movedim(1, -1)).clamp(0, 1)
            if black_match > 0 and generated_mask is not None:
                # black point: the darkest 1% inside the new person against the darkest 1% of the footage around
                # them (original person included), per channel, smoothed over time; a toe that fades out by mid-gray
                inner = _erode(newp, 3) > 0.5
                near = dil_hard48 > 0.5
                off = torch.zeros((e - s, 3), device=dev)
                for i in range(e - s):
                    pg, pp = gen[i][inner[i]], plate[i][near[i]]
                    if pg.shape[0] > 2000 and pp.shape[0] > 2000:
                        pg_s = pg[::max(1, pg.shape[0] // 200000)]
                        pp_s = pp[::max(1, pp.shape[0] // 200000)]
                        kg = max(1, int(round(0.01 * (pg_s.shape[0] - 1))) + 1)
                        kp = max(1, int(round(0.01 * (pp_s.shape[0] - 1))) + 1)
                        d = (torch.kthvalue(pg_s, kg, dim=0).values
                             - torch.kthvalue(pp_s, kp, dim=0).values).clamp(-0.08, 0.08)
                        black_state = d if black_state is None else 0.8 * black_state + 0.2 * d
                    if black_state is not None:
                        off[i] = black_state
                black_log.append(off.mean(0))
                toe = (1 - gen / 0.4).clamp(0, 1) ** 2
                where = alpha[..., None] if snap else 1.0
                gen = (gen - off[:, None, None] * toe * where * float(black_match)).clamp(0, 1)
            if detail_match:
                pc, gc = plate.movedim(-1, 1), gen.movedim(-1, 1)
                layers, low = _band_split(gc)
                gains = _band_gains(pc, gc, wbg, gen_layers=layers)
                for i in range(gains.shape[0]):  # smooth over time so the detail level doesn't pump
                    band_state = gains[i] if band_state is None else 0.8 * band_state + 0.2 * gains[i]
                    gains[i] = band_state
                band_log.append(gains.mean(0))
                for k, layer in enumerate(layers):
                    low = low + layer * gains[:, k, None, None, None]
                gen = low.movedim(1, -1).clamp(0, 1)
            if soften > 0:
                gen = _blur(gen.movedim(-1, 1), float(soften)).movedim(1, -1)
            if grain > 0:
                pg_blur = _blur(torch.cat((plate.movedim(-1, 1), gen.movedim(-1, 1)), dim=1), 1.2)
                hp_p = plate - pg_blur[:, :3].movedim(1, -1)
                hp_g = gen - pg_blur[:, 3:].movedim(1, -1)
                band = wbg.movedim(1, -1)  # measured on background that both show, not the people's own texture
                cnt = band.sum(dim=(1, 2))
                if float(cnt.min()) < 5000:
                    band = torch.ones_like(hard)[..., None] if matte == "full frame" else (_dilate(hard, 96) > 0).float()[..., None]
                    cnt = band.sum(dim=(1, 2))
                cnt = cnt.clamp(min=1)
                vp = ((hp_p ** 2) * band).sum(dim=(1, 2)) / cnt
                vg = ((hp_g ** 2) * band).sum(dim=(1, 2)) / cnt
                add = (vp - vg).clamp(min=0).sqrt() * grain / GRAIN_SHARE
                noise = torch.randn((e - s, 1, h, w), device=dev, generator=gen_g)
                noise = _blur(noise, 0.6)
                noise = noise / noise.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                chroma = torch.randn((e - s, 3, h, w), device=dev, generator=gen_g) * 0.3
                noise = (noise + chroma).movedim(1, -1) / math.sqrt(1 + 0.09)
                gen = (gen + noise * add[:, None, None]).clamp(0, 1)
                stats.append(float(add.mean()))
            if reveal:
                # behind the new person, where the original one stood: the footage's own background from other frames
                behind = gen.clone()
                # skip where the original person's props were, because the new person usually holds the same thing
                # there and it isn't part of their matte
                held = (_dilate(pm[s:e].to(dev).float(), original_grow + 2 * feather) > 0.5
                        if original_props_mask is not None else None)
                for i in range(e - s):
                    nd = (soft[i] > 0.004) & (alpha[i] < 0.996)
                    if held is not None:
                        nd = nd & ~held[i]
                    res = _moving_fill(original, busy_all, flows, s + i, nd, n, int(reveal_search), int(reveal_frames),
                                       gen_g, dev, orig_dev=orig_dev, busy_dev=busy_dev)
                    progress.update(20)
                    if res is None:
                        continue
                    y0, y1, x0, x1, fill, wgt = res
                    # contact shadows: right next to the new person, where the render is much darker than the
                    # footage's background (the gap between their hand and the branch it holds), the render stays;
                    # the bright background there would show as a line along them
                    a_c, g_c = alpha[i, y0:y1, x0:x1], gen[i, y0:y1, x0:x1].movedim(-1, 0)
                    seen = (a_c < 0.5).float()[None, None]
                    cs = _blur(torch.cat((seen, g_c.mean(0)[None, None] * seen, fill.mean(0)[None, None] * seen), dim=1), 2.0)
                    dn = cs[:, 0:1].clamp(min=0.05)
                    ratio = (cs[:, 1:2] / dn + 0.02) / (cs[:, 2:3] / dn + 0.02)
                    shade = ((0.6 - ratio) / 0.15).clamp(0, 1)[0] * (_dilate((a_c > 0.5).float()[None], 8) > 0).float()
                    wgt = (wgt * (1 - _blur(_dilate(shade, 2)[None], 1.5)[0, 0]).clamp(0, 1))[..., None]
                    behind[i, y0:y1, x0:x1] = behind[i, y0:y1, x0:x1] * (1 - wgt) + fill.movedim(0, -1) * wgt
                    rev_got += float((wgt[..., 0] * soft[i, y0:y1, x0:x1] * (1 - alpha[i, y0:y1, x0:x1])).sum())
                    rev_need += float((soft[i] * (1 - alpha[i])).sum())
                gen = gen * alpha[..., None] + behind * (1 - alpha[..., None])
            if snap and clean_plate is not None:
                # behind the new person: the film's own background (clean plate) instead of the render's
                cp = _resize(clean_plate[s:e, ..., :3], h, w).to(dev).float()
                v = (_mask_resize(clean_plate_valid[s:e].float(), h, w).to(dev) if clean_plate_valid is not None
                     else torch.ones_like(alpha))
                # a soft join with the render where the plate has nothing, kept inside the valid part
                v = torch.minimum(v, 1 - _blur(_dilate((v < 0.5).float(), 3)[:, None], 1.5)[:, 0]).clamp(0, 1)[..., None]
                # an inpainted plate (VOID) is close to the footage but not exact: tone-match it on the shared
                # background inside its box, and give it the footage's grain
                wv = wbg * (v.movedim(-1, 1) > 0.5).float()
                if local_match > 0 and float(wv.sum()) > 5000:
                    b_cw = _blur(torch.cat(((plate - cp).movedim(-1, 1) * wv, wv), dim=1), float(local_match))
                    cp = (cp + (b_cw[:, :3] / b_cw[:, 3:4].clamp(min=1e-3)).movedim(1, -1)).clamp(0, 1)
                if grain > 0:
                    hp_c = cp - _blur(cp.movedim(-1, 1), 1.2).movedim(1, -1)
                    vc = ((hp_c ** 2) * band).sum(dim=(1, 2)) / cnt
                    addc = (vp - vc).clamp(min=0).sqrt() * grain / GRAIN_SHARE
                    nz = _blur(torch.randn((e - s, 1, h, w), device=dev, generator=gen_g), 0.6)
                    nz = nz / nz.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                    nz = (nz + torch.randn((e - s, 3, h, w), device=dev, generator=gen_g) * 0.3).movedim(1, -1) / math.sqrt(1.09)
                    cp = (cp + nz * addc[:, None, None]).clamp(0, 1)
                behind = cp * v + gen * (1 - v)
                gen = gen * alpha[..., None] + behind * (1 - alpha[..., None])
            if weights is not None:
                soft = soft * weights[s:e, None, None].to(soft.device)
            a = soft[..., None]
            out[s:e] = (plate * (1 - a) + gen * a).to(out.dtype).cpu()
            soft_all[s:e] = soft.cpu()
            progress.update(3 * (e - s))
        info = "%d frames at %dx%d\nthe pasted layer covers %.1f%% of the frame on average" % (
            n, w, h, 100.0 * float(soft_all.mean(dtype=torch.float64)))
        if stats:
            info += "\ngrain added %.4f" % (sum(stats) / len(stats))
        if rem_log:
            info += "\noriginal-person remnants cleaned %.0f px/frame" % (sum(rem_log) / len(rem_log))
        if rev_need:
            info += "\n%.0f%% of the revealed background taken from the footage" % (100.0 * rev_got / rev_need)
        if black_log:
            info += "\nblacks lowered by " + " ".join("%.3f" % float(v) for v in torch.stack(black_log).mean(0))
        if band_log:
            info += "\ndetail gains (fine to coarse) " + " ".join("%.2f" % float(v) for v in torch.stack(band_log).mean(0))
        need = "needs generated_mask, matte per frame and edge snap to the render"
        ignored = [name for name, used in (("clean_plate", clean_plate is None or snap),
                                           ("revealed_background footage", revealed_background != "footage" or snap),
                                           ("black_match", black_match <= 0 or generated_mask is not None))
                   if not used]
        if ignored:
            info += "\nignored: %s (%s)" % (", ".join(ignored), need if ignored != ["black_match"] else "needs generated_mask")
        info = "\n".join([info, *longer])
        out_of_shape = _stretch(generated.shape[2], generated.shape[1], w, h)
        if out_of_shape > STRETCH:
            info = ("WARNING: generated is %dx%d and original %dx%d, so the render was stretched by %.0f%% to fit. Crop "
                    "one of them to the other's shape first.\n"
                    % (generated.shape[2], generated.shape[1], w, h, 100 * out_of_shape)) + info
        if generated_mask is not None and matte == "per frame":
            missing = _missing(om_u8, newp_all)
            if missing:
                info = ("WARNING: generated_mask shows no one near the original person on %d of %d frames (%s), so the new "
                        "person isn't pasted there. Check the track on the render, or raise search_radius.\n"
                        % (len(missing), n, _frame_list(missing))) + info
        info = _past_the_end(n, holdout_frames) + info
        if matte != "full frame" and not bool(om_u8.any()):
            info = "WARNING: original_mask is empty, so nothing was replaced.\n" + info
        if original.shape[0] != generated.shape[0]:
            info = ("WARNING: original has %d frames and generated %d; the output has the shorter, %d.\n"
                    % (original.shape[0], generated.shape[0], n)) + info
        return io.NodeOutput(out, soft_all, ui=ui.PreviewText(info))


NODES = [ReplacementComposite]
