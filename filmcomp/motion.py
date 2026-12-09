"""Match Motion Blur: give generated frames the shutter blur that film has on fast movement.

Video models render fast hands and props crisp, while the film smears them (a 180-degree shutter exposes for half of
each frame's time). This measures each frame's motion with optical flow (between its neighbors) and averages every
pixel along its own motion path, over the shutter's share of a frame. Still areas stay sharp.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
from comfy_api.latest import io, ui

from .ops import REPORTING, _frames, _mask_resize

CATEGORY = "FilmComp/Motion"


def _gray_small(x, scale):
    g = (x[..., :3].float().mean(-1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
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
                        "(a 180-degree shutter is 0.5; 0.2 by default, see the tooltip). Fast hands and props smear like the film's; still areas stay sharp. "
                        "Run it before Film Grain Match.",
            inputs=[
                io.Image.Input("images", tooltip="The shot to blur."),
                io.Mask.Input("mask", optional=True, tooltip="Only blur here (e.g. the new person or the comp's matte)."),
                io.Float.Input("shutter", default=0.2, min=0.0, max=1.0, step=0.05,
                               tooltip="Share of a frame's motion the blur covers. A 180-degree film shutter is 0.5, "
                                       "but optical flow overstates motion where hands cross a face; on a fast hand "
                                       "move 0.15-0.25 brought the face to the plate's sharpness and 0.5 "
                                       "made it much softer."),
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
        dev = comfy.model_management.get_torch_device()
        n, H, W = images.shape[0], images.shape[1], images.shape[2]
        mask = _frames(mask, n, "Match Motion Blur", "mask")
        if n < 3 or shutter <= 0:
            why = "shutter is 0" if shutter <= 0 else "fewer than 3 frames"
            return io.NodeOutput(images, "nothing to do: " + why, ui=ui.PreviewText("Nothing to do: %s." % why))
        scale = min(1.0, 960.0 / W)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        small = [_gray_small(images[t], scale) for t in range(n)]
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        base = torch.stack([xs, ys], -1)[None]
        offs = torch.linspace(-0.5, 0.5, samples, device=dev) * shutter          # share of the per-frame motion
        out = images.clone()
        moved, peak = [], 0.0
        pbar = comfy.utils.ProgressBar(n)
        for t in range(n):
            a, b = small[max(t - 1, 0)], small[min(t + 1, n - 1)]
            span = min(t + 1, n - 1) - max(t - 1, 0)
            flow = dis.calc(a, b, None) / max(span, 1) / scale                   # px per frame, full resolution
            v = torch.from_numpy(cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR)).to(dev)
            speed = v.norm(dim=-1)
            on = ((speed - min_motion) / max(min_motion, 1e-3)).clamp(0, 1)   # soft ramp from min_motion to 2x
            if mask is not None:
                on = on * _mask_resize(mask[min(t, mask.shape[0] - 1)][None].float(), H, W)[0].to(dev).clamp(0, 1)
            if float(on.max()) == 0:
                pbar.update(1)
                continue
            img = images[t:t + 1, ..., :3].to(dev).float().movedim(-1, 1)
            vn = v / torch.tensor([(W - 1) / 2, (H - 1) / 2], device=dev)        # to grid units
            acc = torch.zeros_like(img)
            for o in offs:
                acc += F.grid_sample(img, base + vn[None] * o, mode="bilinear", padding_mode="border",
                                     align_corners=True)
            blurred = acc / len(offs)
            w = on[None, None]
            res = img * (1 - w) + blurred * w
            out[t, ..., :3] = res[0].movedim(0, -1).clamp(0, 1).to(out.device, out.dtype)
            moved.append(float((on > 0.5).float().mean()))
            sp = speed[on > 0.5]
            if sp.numel():
                # the 99th percentile, not the single fastest vector, which flow noise can inflate
                peak = max(peak, float(torch.quantile(sp[::max(1, sp.numel() // 200000)].float(), 0.99)))
            pbar.update(1)
        text = ("Motion blur, shutter %.2f: %d of %d frames have motion above %.1f px; up to %.0f%% of a frame "
                "blurred; fast moves reach %.1f px per frame (99th percentile), a blur of %.1f px" % (
                    shutter, len(moved), n, min_motion, 100 * max(moved or [0]), peak, peak * shutter))
        return io.NodeOutput(out, text, ui=ui.PreviewText(text))


NODES = [MatchMotionBlur]
