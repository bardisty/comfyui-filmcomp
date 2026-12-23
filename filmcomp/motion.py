"""Match Motion Blur: give generated frames the shutter blur that film has on fast movement.

Video models render fast hands and props crisp, while the film smears them (a 180-degree shutter exposes for half of
each frame's time). This measures each frame's motion with optical flow to both neighbors, at that frame's own
pixels, and averages every pixel along its own motion path, over the shutter's share of a frame. Still areas stay sharp.
"""

import threading

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io, ui

from .ops import REPORTING, _frames, _longer, _map_pool, _mask_resize

CATEGORY = "FilmComp/Motion"


_CHUNK = 16       # frames whose flows are held at once


def _sq(f):
    return (f * f).sum(0)


def _round_trip(fwd, back, grid):
    """Where fwd (this frame to a neighbor) is confirmed by back (that neighbor to this frame): following fwd and then
    back should return to the start. The usual test (Sundaram et al. 2010): the round trip misses by less than 1% of
    the squared motion plus 0.5 px squared. Flows are (2, h, w) in px; grid(f) gives the sampling grid for f."""
    ret = F.grid_sample(back[None], grid(fwd), mode="bilinear", padding_mode="border", align_corners=True)[0]
    return _sq(fwd + ret) < 0.01 * (_sq(fwd) + _sq(ret)) + 0.5


def _velocity(flows, t, n, grid):
    """Frame t's motion in px per frame, measured at frame t's pixels: the mean of the flow to the next frame and the
    reversed flow to the previous one. Where something covers or uncovers the background one of the two has no match,
    so it fails the round trip and the other is used; where both fail, the slower one, so still areas stay sharp. The
    first and last frames have one neighbor: its flow, and none where it fails the round trip."""
    if t == 0 or t == n - 1:
        u = 1 if t == 0 else n - 2
        return flows[(t, u)] * _round_trip(flows[(t, u)], flows[(u, t)], grid) * (u - t)
    fwd, bwd = flows[(t, t + 1)], -flows[(t, t - 1)]
    ok_f = _round_trip(fwd, flows[(t + 1, t)], grid)
    ok_b = _round_trip(flows[(t, t - 1)], flows[(t - 1, t)], grid)
    neither, f_slower = ~(ok_f | ok_b), _sq(fwd) <= _sq(bwd)
    w_f, w_b = (ok_f | (neither & f_slower)).float(), (ok_b | (neither & ~f_slower)).float()
    return (fwd * w_f + bwd * w_b) / (w_f + w_b)


def _flow_scale(h, w):
    scale = min(1.0, 960.0 / w)
    # DIS builds a pyramid from the reduced image. Its shortest side needs 16 pixels.
    return scale if round(min(h, w) * scale) >= 16 else None


def _gray_small(x, scale):
    arr = x[..., :3].detach().cpu().float().numpy()
    g = (np.clip(arr.mean(axis=-1), 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class MatchMotionBlur(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompMatchMotionBlur",
            display_name="FilmComp: Match Motion Blur",
            search_aliases=["filmcomp", "motion blur", "shutter", "blur"],
            category=CATEGORY,
            **REPORTING,
            description="Adds the film's shutter blur to generated frames: measures each frame's motion with optical "
                        "flow and averages every pixel along its own motion over the shutter's share of a frame "
                        "(0.5 by default, a 180-degree film shutter). Fast hands and props smear like the film's; still areas stay sharp. "
                        "Run it before Film Grain Match.",
            inputs=[
                io.Image.Input("images", tooltip="The shot to blur."),
                io.Mask.Input("mask", optional=True, tooltip="Only blur here (e.g. the new person or the comp's matte)."),
                io.Float.Input("shutter", default=0.5, min=0.0, max=1.0, step=0.05,
                               tooltip="Share of a frame's motion the blur covers. A 180-degree film shutter is 0.5. "
                                       "On a fast hand move, 0.5 smeared the hand like film and the face kept 99% of "
                                       "its fine detail; 0.2 left the hand nearly as crisp as the render."),
                io.Int.Input("samples", default=9, min=2, max=32, tooltip="Samples along the motion path."),
                io.Float.Input("min_motion", default=2.0, min=0.0, max=20.0, step=0.1,
                               tooltip="Motion (px per frame) below which nothing is blurred; full blur from twice "
                                       "this (flow noise on still areas is about 1 px)."),
            ],
            outputs=[io.Image.Output(display_name="images"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
        )

    @classmethod
    def execute(cls, images, shutter, samples, min_motion, mask=None) -> io.NodeOutput:
        n = len(images)
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Match Motion Blur", "mask")
        if n < 3 or shutter <= 0:
            why = "shutter is 0" if shutter <= 0 else "fewer than 3 frames"
            return io.NodeOutput(images, "nothing to do: " + why, ui=ui.PreviewText("Nothing to do: %s." % why))
        out, text = cls.blur(images, shutter, samples, min_motion, mask)
        text = "\n".join([text, *longer])
        return io.NodeOutput(out, text, ui=ui.PreviewText(text))

    @staticmethod
    def blur(images, shutter, samples, min_motion, mask=None, *, inplace=False, keep=None):
        """A streamed window includes neighbors outside keep for flow only. Its caller reports progress."""
        dev = comfy.model_management.get_torch_device()
        n, H, W = images.shape[:3]
        scale = _flow_scale(H, W)
        if scale is None:
            return images, "Motion blur skipped. Frames are too small for optical flow."
        small = _map_pool(lambda t: _gray_small(images[t], scale), range(n))
        tls = threading.local()

        def _pair(job):                                                      # flow between neighbors, small px
            a, b = job
            dis = getattr(tls, "dis", None)
            if dis is None:
                dis = tls.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            return dis.calc(small[a], small[b], None)

        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        base = torch.stack([xs, ys], -1)[None]
        sh, sw = small[0].shape
        sbase = torch.stack(torch.meshgrid(torch.linspace(-1, 1, sw, device=dev), torch.linspace(-1, 1, sh, device=dev),
                                           indexing="xy"), -1)[None]
        s_half = torch.tensor([2.0 / max(sw - 1, 1), 2.0 / max(sh - 1, 1)], device=dev)

        def grid(f):
            return sbase + f.permute(1, 2, 0)[None] * s_half

        offs = torch.linspace(-0.5, 0.5, samples, device=dev) * shutter          # share of the per-frame motion
        inv_half = torch.tensor([2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)], device=dev)
        sample_chunk = max(1, min(samples, (256 << 20) // max(1, H * W * 3 * 4)))
        static_mask = (mask is not None and (mask.shape[0] == 1 or mask.stride(0) == 0))
        cached_mask = (_mask_resize(mask[0:1].float(), H, W)[0].to(dev).clamp(0, 1) if static_mask else None)
        # All flow inputs are already in small. Finish Shot owns a private batch and can reuse each
        # frame's storage once its motion samples have been taken.
        out = images if inplace else images.clone()
        moved, peak = [], 0.0
        pbar = comfy.utils.ProgressBar(n) if keep is None else None
        start, stop = keep if keep is not None else (0, n)
        flows = {}
        for t in range(start, stop):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if (t - start) % _CHUNK == 0:          # flows both ways between the next frames and their neighbors
                lo, hi = max(t - 1, 0), min(t + _CHUNK, n - 1)
                flows = {j: f for j, f in flows.items() if min(j) >= lo}
                jobs = [(a, a + d) for a in range(lo, hi + 1) for d in (-1, 1)
                        if lo <= a + d <= hi and (a, a + d) not in flows]
                flows.update((j, torch.from_numpy(f).to(dev).permute(2, 0, 1))
                             for j, f in zip(jobs, _map_pool(_pair, jobs)))
            fl = _velocity(flows, t, n, grid)[None] / scale
            if fl.shape[2:] != (H, W):
                fl = F.interpolate(fl, size=(H, W), mode="bilinear", align_corners=False)
            v = fl[0].permute(1, 2, 0)                                          # px per frame, full resolution
            speed = v.norm(dim=-1)
            on = ((speed - min_motion) / max(min_motion, 1e-3)).clamp(0, 1)   # soft ramp from min_motion to 2x
            if mask is not None:
                m_t = cached_mask if cached_mask is not None else _mask_resize(mask[min(t, mask.shape[0] - 1)][None].float(), H, W)[0].to(dev).clamp(0, 1)
                on = on * m_t
            if float(on.max()) == 0:
                if pbar is not None:
                    pbar.update(1)
                continue
            img = images[t:t + 1, ..., :3].to(dev).float().movedim(-1, 1)
            vn = v * inv_half                                                    # to grid units
            acc = torch.zeros_like(img)
            for s0 in range(0, samples, sample_chunk):
                oc = offs[s0:s0 + sample_chunk]
                b_cnt = oc.shape[0]
                grids = base + vn[None] * oc.view(b_cnt, 1, 1, 1)
                acc += F.grid_sample(img.expand(b_cnt, -1, -1, -1), grids, mode="bilinear", padding_mode="border",
                                     align_corners=True).sum(0, keepdim=True)
            blurred = acc / samples
            w = on[None, None]
            res = img * (1 - w) + blurred * w
            out[t, ..., :3] = res[0].movedim(0, -1).clamp(0, 1).to(out.device, out.dtype)
            if pbar is None:
                continue
            moved_mask = on > 0.5
            moved.append(float(moved_mask.float().mean()))
            sp = speed[moved_mask]
            if sp.numel():
                # the 99th percentile, not the single fastest vector, which flow noise can inflate
                sp_s = sp[::max(1, sp.numel() // 200000)].float()
                k99 = max(1, min(sp_s.numel(), int(round(0.99 * (sp_s.numel() - 1))) + 1))
                peak = max(peak, float(torch.kthvalue(sp_s, k99).values))
            pbar.update(1)
        if pbar is None:
            return out, ""
        text = ("Motion blur, shutter %.2f: %d of %d frames have motion above %.1f px; up to %.0f%% of a frame "
                "blurred; fast moves reach %.1f px per frame (99th percentile), a blur of %.1f px" % (
                    shutter, len(moved), n, min_motion, 100 * max(moved or [0]), peak, peak * shutter))
        return out, text


NODES = [MatchMotionBlur]
