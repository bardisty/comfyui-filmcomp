"""Shared tensor helpers: resizing, masks, morphology, blur, sampling."""
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io

BATCH = 8

# Schema flag for nodes that show a report. ComfyUI re-sends a flagged node's report when the node comes from the cache
# (another run with nothing changed, or the same graph opened again), so the report box fills in instead of staying
# empty. The flag needs ComfyUI 0.19 or later; older versions run without it.
REPORTING = ({"has_intermediate_output": True}
             if "has_intermediate_output" in getattr(io.Schema, "__dataclass_fields__", {}) else {})


def _resize(x, h, w):
    """[N, H, W, C] -> [N, h, w, C], bicubic, clamped."""
    if x.shape[1:3] == (h, w):
        return x
    return comfy.utils.common_upscale(x.movedim(-1, 1), w, h, "bicubic", "disabled").movedim(1, -1).clamp(0, 1)


def _frames(m, n, node, name):
    """A mask or image batch with one frame per shot frame: a single frame is used for the whole shot, a longer one
    is cut to n, and a shorter one is an error that names both counts."""
    if m is None:
        return None
    k = m.shape[0]
    if k == 1 and n > 1:
        return m.expand(n, *m.shape[1:])
    if k < n:
        raise ValueError("%s: %s has %d frames but the shot has %d. Connect one frame per shot frame, or a single "
                         "frame to use for the whole shot." % (node, name, k, n))
    return m[:n]


def _mask_resize(m, h, w):
    if m.shape[1:3] == (h, w):
        return m
    return F.interpolate(m[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]


def _max_square(x, r):
    """[N, C, H, W] -> the max over the (2r+1)-px square around each pixel. A row pass and then a column pass give the
    same result as one square max-pool at 2(2r+1) comparisons per pixel instead of (2r+1)^2."""
    return F.max_pool2d(F.max_pool2d(x, (1, 2 * r + 1), 1, (0, r)), (2 * r + 1, 1), 1, (r, 0))


def _dilate(m, px):
    """[N, H, W] binary-ish mask, dilation by px with a near-round (octagonal) shape: a square of side 0.41*px grown
    by a diamond of 0.59*px, so diagonals grow by px too instead of 1.41*px."""
    if px <= 0:
        return m
    s = int(round(px * 0.4142))
    x = m[:, None]
    if s > 0:
        x = _max_square(x, s)
    for _ in range(px - s):
        x = torch.maximum(F.max_pool2d(x, (1, 3), stride=1, padding=(0, 1)),
                          F.max_pool2d(x, (3, 1), stride=1, padding=(1, 0)))
    return x[:, 0]


def _blur(x, sigma):
    """Separable gaussian over the last two dims of [N, C, H, W]."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(sigma * 3)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t * t) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _track_one_object(m):
    """[n, H, W] binary masks -> the same with only one connected piece per frame: the piece that overlaps the previous
    frame's choice most (the largest piece to start, or when nothing overlaps)."""
    import cv2
    import numpy as np
    out = torch.zeros_like(m)
    prev = None
    for t in range(m.shape[0]):
        a = (m[t].numpy() > 0).astype(np.uint8)
        k, lab, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        if k <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        pick = 1 + int(np.argmax(areas))
        if prev is not None:
            grown = cv2.dilate(prev, np.ones((31, 31), np.uint8)) > 0
            overlap = np.bincount(lab[grown], minlength=k)[1:]
            if overlap.max() > 0:
                pick = 1 + int(np.argmax(overlap))
        chosen = (lab == pick).astype(np.uint8)
        out[t] = torch.from_numpy(chosen.astype(np.float32))
        prev = chosen
    return out


def _sample(img, px, py, mode="bilinear"):
    """img [1, C, h, w] read at pixel coordinates px, py [h', w'] -> [1, C, h', w'] (edge pixels repeat outside)."""
    hh, ww = img.shape[2:]
    g = torch.stack([(px + 0.5) / ww * 2 - 1, (py + 0.5) / hh * 2 - 1], -1)[None]
    return F.grid_sample(img, g, mode=mode, padding_mode="border", align_corners=False)


def _fill_flow(flow, valid):
    """Background motion at half the size of flow [1, 2, h, w]: the flow itself where `valid` [1, 1, h, w]
    (background seen in both frames), carried smoothly into the holes (people) from the background around them, fine
    scale first. -> [1, 2, h/2, w/2], same units as flow."""
    f, v = F.avg_pool2d(flow * valid, 2), F.avg_pool2d(valid, 2)
    out, have = torch.zeros_like(f), torch.zeros_like(v)
    for sg in (2.0, 6.0, 16.0, 48.0):
        num, den = _blur(f, sg), _blur(v, sg)
        use = (den > 0.2).float() * (1 - have)
        out = out + use * num / den.clamp(min=1e-4)
        have = have + use
    out = out + (1 - have) * f.sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True).clamp(min=1)
    # where the background is seen, its own motion, unsmoothed: near and far things (a branch in front of distant
    # trees) move differently, and smoothing across their edge misplaces both
    return torch.where(v > 0.99, f, out)


def _background_flows(original, busy, n, h, w, dev, pbar=None):
    """Frame-to-frame motion of the background (dense DIS optical flow at half resolution, people masked out and
    filled in from the background around them). -> {+1: [n], -1: [n]} of [1, 2, h/4, w/4] float16 fields in
    half-resolution pixels: [d][t] takes frame t to frame t + d."""
    import cv2
    import numpy as np
    h2, w2 = h // 2, w // 2
    gray = np.empty((n, h2, w2), np.uint8)
    for t in range(n):
        g = (original[t, ..., :3].float().mean(-1) * 255).round().clamp(0, 255).byte().numpy()
        gray[t] = cv2.resize(g, (w2, h2), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ys, xs = torch.meshgrid(torch.arange(h2, device=dev, dtype=torch.float32),
                            torch.arange(w2, device=dev, dtype=torch.float32), indexing="ij")
    flows = {1: [], -1: []}
    zero = torch.zeros((1, 2, h2 // 2, w2 // 2), dtype=torch.float16)
    for t in range(n):
        bt = F.max_pool2d(busy[t:t + 1, None].to(dev).float(), 2)
        for d in (1, -1):
            s = t + d
            if not 0 <= s < n:
                flows[d].append(zero)
                continue
            f = torch.from_numpy(dis.calc(gray[t], gray[s], None)).to(dev).permute(2, 0, 1)[None]
            x1, y1 = xs + f[0, 0], ys + f[0, 1]
            bs = _sample(F.max_pool2d(busy[s:s + 1, None].to(dev).float(), 2), x1, y1)
            inb = ((x1 >= 0) & (x1 <= w2 - 1) & (y1 >= 0) & (y1 <= h2 - 1)).float()[None, None]
            flows[d].append(_fill_flow(f, (1 - bt) * (bs < 0.01).float() * inb).half().cpu())
        if pbar is not None:
            pbar.update(1)
    return flows


def _moving_fill(original, busy, flows, t, nd, n, search_frames, k, gen_g, dev):
    """The real background behind frame t's pixels `nd` ([h, w] bool, on dev), for a moving camera. Each pixel is
    followed along the background's motion into the frames before and after, until it lands on visible background
    there (outside `busy`). The nearest `k` such frames are tone-matched to this frame on the background that both show
    and averaged; each fades out toward the edge of what it can see, so the pieces join without seams. The grain lost
    by averaging is added back. -> None, or (y0, y1, x0, x1, fill [3, y1-y0, x1-x0], weight [y1-y0, x1-x0] 0..1)."""
    h, w = nd.shape
    ys, xs = torch.nonzero(nd, as_tuple=True)
    if len(ys) == 0:
        return None
    y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
    nd = nd[y0:y1, x0:x1]
    free_t = (~busy[t, y0:y1, x0:x1]).to(dev)
    tgt = original[t, y0:y1, x0:x1, :3].to(dev).float().movedim(-1, 0)
    gy, gx = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32),
                            torch.arange(x0, x1, device=dev, dtype=torch.float32), indexing="ij")
    pos = {1: (gx, gy), -1: (gx, gy)}
    acc = torch.zeros_like(tgt)
    wsum, w2sum, cap = (torch.zeros(tgt.shape[1:], device=dev) for _ in range(3))
    sigma = None
    for j in range(1, search_frames + 1):
        for d in (1, -1):
            s = t + d * j
            if not 0 <= s < n:
                continue
            px, py = pos[d]
            fl = _sample(flows[d][s - d].to(dev).float(), (px - 1.5) / 4, (py - 1.5) / 4)
            px, py = px + 2 * fl[0, 0], py + 2 * fl[0, 1]
            pos[d] = (px, py)
            inb = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
            fr = inb & (_sample(busy[s:s + 1, None].to(dev).float(), px, py)[0, 0] < 0.001)
            wanted = bool((nd & fr & (cap < k)).any())
            if sigma is None or wanted:
                col = _sample(original[s:s + 1, ..., :3].to(dev).float().movedim(-1, 1), px, py, "bicubic")[0]
                both = (free_t & fr).float()[None, None]
            if sigma is None:
                # grain strength: the fine-detail difference from the neighboring frame on the same background
                # (median-based, so a few bad matches don't skew it)
                dd = tgt - col
                dd = (dd - _blur(dd[None], 2.0)[0])[:, both[0, 0] > 0]
                sigma = (dd.abs().median(1).values / 0.6745 / math.sqrt(2) if dd.shape[1] > 500
                         else torch.zeros(3, device=dev))
            if not wanted:
                continue
            # light and exposure drift between the frames: the smoothed difference on background that both show
            d4, b4 = F.avg_pool2d((tgt - col)[None] * both, 4, ceil_mode=True), F.avg_pool2d(both, 4, ceil_mode=True)
            drift = _blur(d4, 6.0) / _blur(b4, 6.0).clamp(min=0.05)
            col = col + F.interpolate(drift, size=col.shape[1:], mode="bilinear", align_corners=False)[0]
            # is this really the same background? What the two frames still differ by on the background next to
            # the pixel (beyond grain): large where the motion was followed wrongly (fast moves, motion blur) or
            # something unmasked moved through
            r4 = (d4 - drift * b4).abs().mean(1, keepdim=True)
            err, known = torch.zeros_like(b4), torch.zeros_like(b4)
            for sg in (3.0, 8.0, 20.0):  # from the nearest background that both frames show
                dn = _blur(b4, sg)
                use = (dn > 0.1).float() * (1 - known)
                err, known = err + use * _blur(r4, sg) / dn.clamp(min=1e-4), known + use
            sure = (1 - (err - 0.04) / 0.05).clamp(0, 1) * known  # 0.04 is about what grain and resampling leave
            sure = F.interpolate(sure, size=col.shape[1:], mode="bilinear", align_corners=False)[0, 0]
            # this frame's weight: 0 at the edge of what it sees, 1 from ~8 px inside; and only while the pixel
            # still lacks its k frames
            fw = ((_blur(fr.float()[None, None], 4.0)[0, 0] - 0.5) * 2).clamp(0, 1) * fr.float() * sure
            wgt = fw * (k - cap).clamp(0, 1)
            acc = acc + col * wgt[None]
            wsum, w2sum, cap = wsum + wgt, w2sum + wgt * wgt, cap + fw
        if j % 4 == 0 and not bool((nd & (cap < k)).any()):
            break
    fill = acc / wsum.clamp(min=1e-3)[None]
    # share of the grain's variance left after averaging, and after resampling (about 0.8, measured)
    kept = 0.8 * w2sum / (wsum * wsum).clamp(min=1e-6)
    noise = _blur(torch.randn((1, 1) + tuple(fill.shape[1:]), device=dev, generator=gen_g), 0.6)[0]
    noise = noise / noise.std().clamp(min=1e-6)
    chroma = torch.randn(fill.shape, device=dev, generator=gen_g) * 0.3
    if sigma is None:
        sigma = torch.zeros(3, device=dev)
    fill = fill + (noise + chroma) / math.sqrt(1.09) * (1 - kept).clamp(0, 1).sqrt()[None] * sigma[:, None, None]
    return y0, y1, x0, x1, fill.clamp(0, 1), wsum.clamp(0, 1) * (nd & (wsum > 0.02)).float()
