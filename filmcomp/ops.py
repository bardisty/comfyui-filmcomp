"""Shared tensor helpers: resizing, masks, morphology, blur, sampling."""
from concurrent.futures import ThreadPoolExecutor, wait
import math
import os
import threading

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io

BATCH = 8
_BLUR_KERNELS = {}
_POOL_WORKERS = max(1, min(16, os.cpu_count() or 1))
_POOL = None
_POOL_LOCK = threading.Lock()
_IN_POOL = threading.local()


def _check_cancel():
    """Stop here if the user pressed Cancel. Call it on the node's own thread."""
    comfy.model_management.throw_exception_if_processing_interrupted()


class _Progress:
    """A node's progress bar. ComfyUI's own bar looks for Cancel only when it sends an update, and it skips many of them,
    so this one looks every time."""

    def __init__(self, total):
        self.bar = comfy.utils.ProgressBar(total)

    def update(self, steps=1):
        _check_cancel()
        self.bar.update(steps)


def _spans(n, progress=None, size=None):
    """(start, end) of each batch of n frames. Cancel stops the loop between batches, and each finished batch moves the
    bar by its frames."""
    size = size or BATCH
    for s in range(0, n, size):
        _check_cancel()
        e = min(n, s + size)
        yield s, e
        if progress is not None:
            progress.update(e - s)


def _map_pool(fn, items, progress=None):
    """Run fn over items using a shared persistent thread pool to avoid per-call thread startup/teardown cost. The calling
    thread looks for Cancel and moves the bar as items finish, in order."""
    items = list(items)
    if getattr(_IN_POOL, "active", False):
        return [fn(x) for x in items]

    def collect(results):
        out = []
        for result in results:
            _check_cancel()
            out.append(result)
            if progress is not None:
                progress.update()
        return out

    if len(items) <= 1 or _POOL_WORKERS <= 1:
        return collect(map(fn, items))
    global _POOL
    pool = _POOL
    if pool is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=_POOL_WORKERS)
            pool = _POOL

    # Inference mode is thread-local. Workers write into tensors allocated by
    # the caller, so capture its mode per call and restore each worker afterward.
    @torch.inference_mode(torch.is_inference_mode_enabled())
    def _run(x):
        _IN_POOL.active = True
        try:
            return fn(x)
        finally:
            _IN_POOL.active = False

    futures = [pool.submit(_run, x) for x in items]
    try:
        return collect(future.result() for future in futures)
    finally:
        # Cancel or an error can end the loop early. Drop the items that haven't started and let the others finish, so
        # that no worker writes to a file or a frame that the caller is about to clean up.
        for future in futures:
            future.cancel()
        wait(futures)


# Schema flag for nodes that show a report. ComfyUI re-sends a flagged node's report when the node comes from the cache
# (another run with nothing changed, or the same graph opened again), so the report box fills in instead of staying
# empty. The flag needs ComfyUI 0.19 or later; older versions run without it.
REPORTING = ({"has_intermediate_output": True}
             if "has_intermediate_output" in getattr(io.Schema, "__dataclass_fields__", {}) else {})

REPORT_TIP = "The node's report as text. It also shows on the node after a run."


def _read_frames(images, start, count=1):
    """Shot measurements use the same sample positions on tensors and file-backed clips."""
    if torch.is_tensor(images):
        return images[start:start + count]
    return images.read(start, count)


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


def _longer(n, **batches):
    """Report lines that name the masks with more frames than the shot. That's often fine, as with the mask of a whole
    film on a render of its first frames. For a range from the middle of the film, though, a mask that wasn't cut to the
    same range lies on the wrong frames. Pass the masks as they came in, before _frames cuts them."""
    names = {}
    for name, batch in batches.items():
        if batch is not None and batch.ndim > 2 and batch.shape[0] > n:
            names.setdefault(batch.shape[0], []).append(name)
    return ["The shot has %s and %s %d, so %s first %s used."
            % ("1 frame" if n == 1 else "%d frames" % n, _listed(v), k, "its" if len(v) == 1 else "their",
               "one is" if n == 1 else "%d are" % n) for k, v in names.items()]


def _listed(names):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


# Model sizes round to multiples of 16 or 32, so a picture scaled to one is always a few percent out of shape
STRETCH = 0.05


def _stretch(w, h, to_w, to_h):
    """How far scaling w x h to to_w x to_h pulls the picture out of shape: 0.15 when one side grows 15% more."""
    across, down = to_w / w, to_h / h
    return max(across, down) / min(across, down) - 1


def _edits(before, after, levels=8):
    """Where a frame was edited: two [H, W, 3] float32 arrays in 0..1 -> [H, W] bool. It compares averages over 5x5 pixels,
    because stabilizing film and restoring its move shifts single pixels at sharp edges by up to 26 of 255 levels. On the
    six bundled clips no average moved by more than 4.1."""
    import cv2
    same = (levels / 255,) * 3
    return cv2.inRange(cv2.blur(cv2.subtract(after, before), (5, 5)), tuple(-v for v in same), same) == 0


def _mask_resize(m, h, w):
    if m.shape[1:3] == (h, w):
        return m
    return F.interpolate(m[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]


def _max_1d_w(x, r):
    """Exact 1D max over [-r, r] along width (last dim) in O(log r) steps via shrinking tripling."""
    w = x.shape[-1]
    if r <= 0:
        return x
    if r >= w - 1:
        return x.amax(dim=-1, keepdim=True).expand_as(x)
    if r <= 2 or (x.is_cuda and r <= 20):
        return F.max_pool2d(x, (1, 2 * r + 1), 1, (0, r))
    xp = F.pad(x, (r, r), value=float("-inf"))
    cur, rem = 0, r
    while rem > 0:
        step = min(2 * cur + 1, rem)
        xp = torch.maximum(torch.maximum(xp[..., :-2 * step], xp[..., step:-step]), xp[..., 2 * step:])
        cur += step
        rem -= step
    return xp


def _max_1d_h(x, r):
    """Exact 1D max over [-r, r] along height (dim -2) in O(log r) steps via shrinking tripling."""
    h = x.shape[-2]
    if r <= 0:
        return x
    if r >= h - 1:
        return x.amax(dim=-2, keepdim=True).expand_as(x)
    if r <= 2 or (x.is_cuda and r <= 20):
        return F.max_pool2d(x, (2 * r + 1, 1), 1, (r, 0))
    xp = F.pad(x, (0, 0, r, r), value=float("-inf"))
    cur, rem = 0, r
    while rem > 0:
        step = min(2 * cur + 1, rem)
        xp = torch.maximum(torch.maximum(xp[..., :-2 * step, :], xp[..., step:-step, :]), xp[..., 2 * step:, :])
        cur += step
        rem -= step
    return xp


def _max_square(x, r):
    """[N, C, H, W] -> the max over the (2r+1)-px square around each pixel. Separable 1D passes in O(log r) steps
    give the exact same result as one square max-pool."""
    if r <= 0:
        return x
    return _max_1d_h(_max_1d_w(x, r), r)


def _dilate(m, px):
    """[N, H, W] binary-ish mask, dilation by px with a near-round (octagonal) shape: a square of side 0.41*px grown
    by a diamond of 0.59*px, so diagonals grow by px too instead of 1.41*px."""
    if px <= 0:
        return m
    s = int(round(px * 0.4142))
    x = m[:, None]
    if s > 0:
        x = _max_square(x, s)
    d = px - s
    if d <= 0:
        return x[:, 0]
    if d <= 3:
        for _ in range(d):
            x = torch.maximum(F.max_pool2d(x, (1, 3), stride=1, padding=(0, 1)),
                              F.max_pool2d(x, (3, 1), stride=1, padding=(1, 0)))
        return x[:, 0]
    # Exact diamond(d) in O(log d) steps: diamond(cur) (+) cross(step) == diamond(cur + step) for step <= cur.
    # Padding by d and shrinking by step on each side keeps every valid intermediate path inside the tensor.
    x = F.pad(x, (d, d, d, d), value=float("-inf"))
    cur, rem = 0, d
    while rem > 0:
        step = 1 if cur == 0 else min(cur, rem)
        s2 = 2 * step
        c = x[..., step:-step, step:-step]
        v = torch.maximum(x[..., :-s2, step:-step], x[..., s2:, step:-step])
        h = torch.maximum(x[..., step:-step, :-s2], x[..., step:-step, s2:])
        x = torch.maximum(c, torch.maximum(v, h))
        cur += step
        rem -= step
    return x[:, 0]


def _blur_exact(x, sigma):
    """Exact separable gaussian over the last two dims of [N, C, H, W] with cached 1D kernels."""
    r = max(1, int(math.ceil(sigma * 3)))
    key = (r, float(sigma), x.device, x.dtype)
    kernels = _BLUR_KERNELS.get(key)
    if kernels is None:
        t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-(t * t) / (2 * sigma * sigma))
        k = k / k.sum()
        kernels = (k.view(1, 1, 1, -1), k.view(1, 1, -1, 1))
        if len(_BLUR_KERNELS) >= 256:
            _BLUR_KERNELS.clear()
        _BLUR_KERNELS[key] = kernels
    kh, kv = kernels
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kh.expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kv.expand(c, 1, -1, 1), groups=c)


def _blur(x, sigma):
    """Separable gaussian over the last two dims of [N, C, H, W]. Wide sigmas on large images run on a
    variance-matched pyramid."""
    if sigma <= 0:
        return x
    if sigma >= 12.0:
        h, w = x.shape[-2], x.shape[-1]
        factor = 4 if sigma >= 24.0 else 2
        if h // factor >= 64 and w // factor >= 64:
            ph, pw = (-h) % factor, (-w) % factor
            xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
            s = F.avg_pool2d(xp, factor)
            sig_s = math.sqrt(max(0.25, (sigma / factor) ** 2 - (factor * factor - 1) / (6.0 * factor * factor)))
            s = _blur_exact(s, sig_s)
            out = F.interpolate(s, size=(h + ph, w + pw), mode="bilinear", align_corners=False)
            return out[..., :h, :w]
    return _blur_exact(x, sigma)


def _track_one_object(m, progress=None):
    """[n, H, W] binary masks -> the same with only one connected piece per frame: the piece that overlaps the previous
    frame's choice most (the largest piece to start, or when nothing overlaps). Moves the bar by n."""
    import cv2
    import numpy as np
    out = torch.zeros_like(m)
    prev = None
    prev_box = None
    kernel = np.ones((31, 31), np.uint8)
    n, h, w = m.shape[0], m.shape[1], m.shape[2]
    chunk = max(1, min(16, (64 << 20) // max(1, h * w * 4)))

    def _cc(t):
        a = m[t].gt(0).to(torch.uint8).numpy()
        return cv2.connectedComponentsWithStats(a, connectivity=8)[:3]

    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        ccs = _map_pool(_cc, range(s0, s1), progress)
        for offset, (k, lab, stats) in enumerate(ccs):
            t = s0 + offset
            if k <= 1:
                continue
            if k == 2:
                pick = 1
            else:
                areas = stats[1:, cv2.CC_STAT_AREA]
                pick = 1 + int(np.argmax(areas))
                if prev is not None:
                    px0, py0, px1, py1 = prev_box
                    rx0, ry0 = max(0, px0 - 15), max(0, py0 - 15)
                    rx1, ry1 = min(w, px1 + 15), min(h, py1 + 15)
                    grown = cv2.dilate(prev[ry0:ry1, rx0:rx1], kernel) > 0
                    overlap = np.bincount(lab[ry0:ry1, rx0:rx1][grown], minlength=k)[1:]
                    if overlap.max() > 0:
                        pick = 1 + int(np.argmax(overlap))
            sx, sy, sw, sh = (int(stats[pick, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                             cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            sub = lab[sy:sy + sh, sx:sx + sw] == pick
            out[t, sy:sy + sh, sx:sx + sw] = torch.from_numpy(sub.astype(np.float32))
            if prev is None:
                prev = np.zeros((h, w), np.uint8)
            else:
                px0, py0, px1, py1 = prev_box
                prev[py0:py1, px0:px1] = 0
            prev[sy:sy + sh, sx:sx + sw] = sub
            prev_box = (sx, sy, sx + sw, sy + sh)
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
    fv = F.avg_pool2d(torch.cat([flow * valid, valid], dim=1), 2)
    f, v = fv[:, :2], fv[:, 2:3]
    out, have = torch.zeros_like(f), torch.zeros_like(v)
    for sg in (2.0, 6.0, 16.0, 48.0):
        b = _blur_exact(fv, sg)
        num, den = b[:, :2], b[:, 2:3]
        use = (den > 0.2).float() * (1 - have)
        out = out + use * num / den.clamp(min=1e-4)
        have = have + use
    out = out + (1 - have) * f.sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True).clamp(min=1)
    # where the background is seen, its own motion, unsmoothed: near and far things (a branch in front of distant
    # trees) move differently, and smoothing across their edge misplaces both
    return torch.where(v > 0.99, f, out)


def _sample_batch(imgs, px, py, mode="bilinear"):
    """imgs [B, C, h, w] read at pixel coordinates px, py [B, h', w'] -> [B, C, h', w']."""
    hh, ww = imgs.shape[2:]
    g = torch.stack([(px + 0.5) / ww * 2 - 1, (py + 0.5) / hh * 2 - 1], -1)
    return F.grid_sample(imgs, g, mode=mode, padding_mode="border", align_corners=False)


def _stage_moving(original, busy, n, dev):
    """Pre-stage original [n, 3, h, w] and busy [n, 1, h, w] on dev when they fit comfortably in VRAM,
    eliminating hundreds of per-step host->device transfers and bounding-box syncs in _moving_fill."""
    if torch.device(dev).type == "cpu":
        return None, None
    h, w = original.shape[1], original.shape[2]
    n_px = n * h * w
    orig_dev = None
    if n_px * 3 * 4 <= (256 << 20):
        orig_dev = original[:n, ..., :3].to(dev, torch.float32).movedim(-1, 1).contiguous()
    elif n_px * 3 * 2 <= (512 << 20):
        orig_dev = original[:n, ..., :3].to(dev, torch.float16).movedim(-1, 1).contiguous()
    busy_dev = busy[:n].to(dev).unsqueeze(1) if n_px <= (256 << 20) else None
    return orig_dev, busy_dev


def _background_flows(original, busy, n, h, w, dev, progress=None):
    """Frame-to-frame motion of the background (dense DIS optical flow at half resolution, people masked out and
    filled in from the background around them). -> {+1: [n], -1: [n]} of [1, 2, h/4, w/4] float16 fields in
    half-resolution pixels: [d][t] takes frame t to frame t + d. Moves the bar by its 2 * (n - 1) flows."""
    import cv2
    import numpy as np
    h2, w2 = h // 2, w // 2
    gray = np.empty((n, h2, w2), np.uint8)

    def _to_gray(t):
        arr = original[t, ..., :3].detach().cpu().numpy().astype(np.float32, copy=False)
        g = np.clip(np.rint(arr.mean(axis=-1) * 255.0), 0.0, 255.0).astype(np.uint8)
        gray[t] = cv2.resize(g, (w2, h2), interpolation=cv2.INTER_AREA)

    _map_pool(_to_gray, range(n))

    # Compute dense DIS optical flow pairs in parallel across CPU cores (each worker owns its DIS instance).
    pairs = [(t, d) for t in range(n) for d in (1, -1) if 0 <= t + d < n]
    tls = threading.local()

    def _calc_pair(td):
        t, d = td
        dis = getattr(tls, "dis", None)
        if dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            tls.dis = dis
        return td, dis.calc(gray[t], gray[t + d], None)

    raw_flows = dict(_map_pool(_calc_pair, pairs, progress))

    ys, xs = torch.meshgrid(torch.arange(h2, device=dev, dtype=torch.float32),
                            torch.arange(w2, device=dev, dtype=torch.float32), indexing="ij")
    busy_half = torch.empty((n, 1, h2, w2), device=dev, dtype=torch.float32)
    for s in range(0, n, BATCH):
        e = min(n, s + BATCH)
        busy_half[s:e] = F.max_pool2d(busy[s:e, None].to(dev).float(), 2)
    # Keep tiny half-precision flow fields on dev when under 256 MB to avoid repeated host transfers in _moving_fill.
    dev = torch.device(dev)
    keep_on_dev = (dev.type != "cpu") and (2 * n * 2 * (h2 // 2) * (w2 // 2) * 2 <= (256 << 20))
    out_dev = dev if keep_on_dev else torch.device("cpu")
    zero = torch.zeros((1, 2, h2 // 2, w2 // 2), dtype=torch.float16, device=out_dev)
    flows = {1: [zero] * n, -1: [zero] * n}

    # Batch _fill_flow across multiple pairs at once to saturate the GPU.
    for p0, p1 in _spans(len(pairs)):
        chunk = pairs[p0:p1]
        f_batch = torch.from_numpy(np.stack([raw_flows.pop(td) for td in chunk])).to(dev).permute(0, 3, 1, 2)
        t_idx = [td[0] for td in chunk]
        s_idx = [td[0] + td[1] for td in chunk]
        bt = busy_half[t_idx]
        x1 = xs[None] + f_batch[:, 0]
        y1 = ys[None] + f_batch[:, 1]
        bs = _sample_batch(busy_half[s_idx], x1, y1)
        inb = ((x1 >= 0) & (x1 <= w2 - 1) & (y1 >= 0) & (y1 <= h2 - 1)).float()[:, None]
        filled = _fill_flow(f_batch, (1 - bt) * (bs < 0.01).float() * inb).half()
        if not keep_on_dev:
            filled = filled.cpu()
        for i, (t, d) in enumerate(chunk):
            flows[d][t] = filled[i:i + 1]
    return flows


# How far past the pixels to fill _moving_fill looks for visible background. It judges the motion match, the light and
# the grain there. `busy` hides the first 8 px or so, so a smaller margin leaves a box-shaped area next to nothing.
FILL_MARGIN = 16


def _moving_fill(original, busy, flows, t, nd, n, search_frames, k, gen_g, dev, orig_dev=None, busy_dev=None):
    """The real background behind frame t's pixels `nd` ([h, w] bool, on dev), for a moving camera. Each pixel is
    followed along the background's motion into the frames before and after, until it lands on visible background
    there (outside `busy`). The nearest `k` such frames are tone-matched to this frame on the background that both show
    and averaged; each fades out toward the edge of what it can see, so the pieces join without seams. The grain lost
    by averaging is added back. -> None, or (y0, y1, x0, x1, fill [3, y1-y0, x1-x0], weight [y1-y0, x1-x0] 0..1)."""
    h, w = nd.shape
    row_any = nd.any(1)
    if not bool(row_any.any()):
        return None
    ys = torch.nonzero(row_any, as_tuple=False)
    xs = torch.nonzero(nd.any(0), as_tuple=False)
    y0, y1 = max(0, int(ys[0]) - FILL_MARGIN), min(h, int(ys[-1]) + FILL_MARGIN + 1)
    x0, x1 = max(0, int(xs[0]) - FILL_MARGIN), min(w, int(xs[-1]) + FILL_MARGIN + 1)
    nd = nd[y0:y1, x0:x1]
    free_t = (~busy_dev[t, 0, y0:y1, x0:x1]) if busy_dev is not None else (~busy[t, y0:y1, x0:x1]).to(dev)
    tgt = (orig_dev[t, :, y0:y1, x0:x1].float() if orig_dev is not None
           else original[t, y0:y1, x0:x1, :3].to(dev).float().movedim(-1, 0))
    gy, gx = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32),
                            torch.arange(x0, x1, device=dev, dtype=torch.float32), indexing="ij")
    pos = {1: (gx, gy), -1: (gx, gy)}
    acc = torch.zeros_like(tgt)
    wsum, w2sum, cap = (torch.zeros(tgt.shape[1:], device=dev) for _ in range(3))
    sigma = None
    staged = orig_dev is not None and busy_dev is not None
    for j in range(1, search_frames + 1):
        dirs = [d for d in (1, -1) if 0 <= t + d * j < n]
        if not dirs:
            break
        if staged and len(dirs) == 2 and sigma is not None:
            s_list = [t + j, t - j]
            px_b = torch.stack((pos[1][0], pos[-1][0]), dim=0)
            py_b = torch.stack((pos[1][1], pos[-1][1]), dim=0)
            fl_in = torch.cat((flows[1][t + j - 1], flows[-1][t - j + 1]), dim=0).float()
            fl = _sample_batch(fl_in, (px_b - 1.5) / 4, (py_b - 1.5) / 4)
            px_b = px_b + 2 * fl[:, 0]
            py_b = py_b + 2 * fl[:, 1]
            pos[1], pos[-1] = (px_b[0], py_b[0]), (px_b[1], py_b[1])
            inb_b = (px_b >= 0) & (px_b <= w - 1) & (py_b >= 0) & (py_b <= h - 1)
            fr_b = inb_b & (_sample_batch(busy_dev[s_list].float(), px_b, py_b)[:, 0] < 0.001)
            col_a = _sample_batch(orig_dev[s_list].float(), px_b, py_b, "bicubic")
            both_a = (free_t[None] & fr_b).float()[:, None]
            db4 = F.avg_pool2d(torch.cat(((tgt[None] - col_a) * both_a, both_a), dim=1), 4, ceil_mode=True)
            d4, b4 = db4[:, :3], db4[:, 3:4]
            b_db = _blur(db4, 6.0)
            drift = b_db[:, :3] / b_db[:, 3:4].clamp(min=0.05)
            col_a = col_a + F.interpolate(drift, size=col_a.shape[2:], mode="bilinear", align_corners=False)
            r4 = (d4 - drift * b4).abs().mean(1, keepdim=True)
            rb4 = torch.cat((r4, b4), dim=1)
            err, known = torch.zeros_like(b4), torch.zeros_like(b4)
            for sg in (3.0, 8.0, 20.0):
                b_rb = _blur(rb4, sg)
                dn = b_rb[:, 1:2]
                use = (dn > 0.1).float() * (1 - known)
                err, known = err + use * b_rb[:, :1] / dn.clamp(min=1e-4), known + use
            sure = (1 - (err - 0.04) / 0.05).clamp(0, 1) * known
            sure = F.interpolate(sure, size=col_a.shape[2:], mode="bilinear", align_corners=False)[:, 0]
            fw_a = ((_blur(fr_b.float()[:, None], 4.0)[:, 0] - 0.5) * 2).clamp(0, 1) * fr_b.float() * sure
            for ai in range(2):
                fw = fw_a[ai]
                wgt = fw * (k - cap).clamp(0, 1)
                acc = acc + col_a[ai] * wgt[None]
                wsum, w2sum, cap = wsum + wgt, w2sum + wgt * wgt, cap + fw
            if j >= (k + 1) // 2 and j % 2 == 0 and not bool((nd & (cap < k)).any()):
                break
            continue

        for d in dirs:
            s = t + d * j
            px, py = pos[d]
            fl_t = flows[d][s - d]
            fl = _sample((fl_t if fl_t.device == dev else fl_t.to(dev)).float(), (px - 1.5) / 4, (py - 1.5) / 4)
            px, py = px + 2 * fl[0, 0], py + 2 * fl[0, 1]
            pos[d] = (px, py)
            inb = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
            if staged:
                fr = inb & (_sample(busy_dev[s:s + 1].float(), px, py)[0, 0] < 0.001)
                wanted = bool((nd & fr & (cap < k)).any())
                if sigma is None or wanted:
                    col = _sample(orig_dev[s:s + 1].float(), px, py, "bicubic")[0]
                    both = (free_t & fr).float()[None, None]
            else:
                xlo, xhi, ylo, yhi = torch.stack([px.min(), px.max(), py.min(), py.max()]).tolist()
                cx0, cx1 = max(0, math.floor(xlo) - 3), min(w, math.ceil(xhi) + 4)
                cy0, cy1 = max(0, math.floor(ylo) - 3), min(h, math.ceil(yhi) + 4)
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                px_c, py_c = px - cx0, py - cy0
                b_src = (busy_dev[s:s + 1, :, cy0:cy1, cx0:cx1].float() if busy_dev is not None
                         else busy[s:s + 1, cy0:cy1, cx0:cx1].unsqueeze(1).to(dev).float())
                fr = inb & (_sample(b_src, px_c, py_c)[0, 0] < 0.001)
                wanted = bool((nd & fr & (cap < k)).any())
                if sigma is None or wanted:
                    o_src = (orig_dev[s:s + 1, :, cy0:cy1, cx0:cx1].float() if orig_dev is not None
                             else original[s:s + 1, cy0:cy1, cx0:cx1, :3].to(dev).float().movedim(-1, 1))
                    col = _sample(o_src, px_c, py_c, "bicubic")[0]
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
            db4 = F.avg_pool2d(torch.cat([(tgt - col)[None] * both, both], dim=1), 4, ceil_mode=True)
            d4, b4 = db4[:, :3], db4[:, 3:4]
            b_db = _blur(db4, 6.0)
            drift = b_db[:, :3] / b_db[:, 3:4].clamp(min=0.05)
            col = col + F.interpolate(drift, size=col.shape[1:], mode="bilinear", align_corners=False)[0]
            # is this really the same background? What the two frames still differ by on the background next to
            # the pixel (beyond grain): large where the motion was followed wrongly (fast moves, motion blur) or
            # something unmasked moved through
            r4 = (d4 - drift * b4).abs().mean(1, keepdim=True)
            rb4 = torch.cat([r4, b4], dim=1)
            err, known = torch.zeros_like(b4), torch.zeros_like(b4)
            for sg in (3.0, 8.0, 20.0):  # from the nearest background that both frames show
                b_rb = _blur(rb4, sg)
                dn = b_rb[:, 1:2]
                use = (dn > 0.1).float() * (1 - known)
                err, known = err + use * b_rb[:, :1] / dn.clamp(min=1e-4), known + use
            sure = (1 - (err - 0.04) / 0.05).clamp(0, 1) * known  # 0.04 is about what grain and resampling leave
            sure = F.interpolate(sure, size=col.shape[1:], mode="bilinear", align_corners=False)[0, 0]
            # this frame's weight: 0 at the edge of what it sees, 1 from ~8 px inside; and only while the pixel
            # still lacks its k frames
            fw = ((_blur(fr.float()[None, None], 4.0)[0, 0] - 0.5) * 2).clamp(0, 1) * fr.float() * sure
            wgt = fw * (k - cap).clamp(0, 1)
            acc = acc + col * wgt[None]
            wsum, w2sum, cap = wsum + wgt, w2sum + wgt * wgt, cap + fw
        if j >= (k + 1) // 2 and not bool((nd & (cap < k)).any()):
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
