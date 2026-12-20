"""A temporary, frame-accurate A/B viewer. One PNG carries both pictures and the optional mask."""
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .ops import REPORTING, _frames, _map_pool


def _pixels(frame, width, height, mask=False):
    x = frame.detach().float().cpu().numpy()
    if not mask:
        x = x[..., :3]
    if x.shape[:2] != (height, width):
        x = cv2.resize(x, (width, height), interpolation=cv2.INTER_LINEAR if mask else cv2.INTER_AREA)
    # cv2.resize drops a singleton channel. A grayscale frame or mask fills all three channels.
    if x.ndim == 2:
        x = x[..., None]
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1]  # RGB -> OpenCV BGR


def _save_preview(node, prefix, render, count, pixels):
    """Write one lossless, synchronized set of tiles per frame. ComfyUI serves these through /view."""
    temp = Path(folder_paths.get_temp_directory())
    temp.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=temp))

    def save(index):
        pair = render(index)
        ok, data = cv2.imencode(".png", pair, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"{node}: couldn't encode the preview.")
        (directory / f"{index}.png").write_bytes(data)

    # Bound simultaneous conversions, especially for 4K frames. No full batch copy on the CPU.
    try:
        batch = max(1, min(4, 4_000_000 // pixels))
        progress = comfy.utils.ProgressBar(count)
        for start in range(0, count, batch):
            comfy.model_management.throw_exception_if_processing_interrupted()
            indices = range(start, min(start + batch, count))
            _map_pool(save, indices)
            progress.update(len(indices))
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory.name


def _save_pairs(a, b, mask, first, count, width, height):
    tiles = 3 if mask is not None else 2

    def render(index):
        t = first + index
        pair = np.empty((height, tiles * width, 3), dtype=np.uint8)
        pair[:, :width] = _pixels(a[0 if len(a) == 1 else t], width, height)
        pair[:, width:2 * width] = _pixels(b[0 if len(b) == 1 else t], width, height)
        if mask is not None:
            pair[:, 2 * width:] = _pixels(mask[t], width, height, mask=True)
        return pair

    return _save_preview("Compare Video", "filmcomp_compare_", render, count, width * height)


class CompareVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompCompareVideo", display_name="FilmComp: Compare Video", category="FilmComp/Write",
            search_aliases=["filmcomp", "compare video", "before after", "A/B", "wipe", "difference"],
            description="Compare two aligned IMAGE batches with a wipe, zoom or difference view. Uses temporary "
                        "8-bit RGB PNGs at the input size. Limit the frame range or width to save disk space.",
            inputs=[
                io.Image.Input("a", display_name="A", lazy=True, tooltip="Before. A single image holds for every frame."),
                io.Image.Input("b", display_name="B", lazy=True, tooltip="After. Match A's size and timing."),
                io.Mask.Input("mask", optional=True, lazy=True,
                              tooltip="Optional yellow overlay. One mask or one per frame, aligned with the inputs."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, tooltip="Shared playback rate."),
                io.Int.Input("start_frame", default=0, min=0, advanced=True, tooltip="First frame to compare, from zero."),
                io.Int.Input("frame_count", default=0, min=0, advanced=True,
                             tooltip="Compare this many frames, or 0 for all remaining pairs."),
                io.Int.Input("max_width", default=0, min=0, max=16384, advanced=True,
                             tooltip="0 keeps native pixels. A smaller width reduces disk use and playback bandwidth."),
                io.Boolean.Input("enabled", optional=True, force_input=True, default=True,
                                 tooltip="When off, skip both image branches and the mask."),
            ],
            outputs=[], is_output_node=True, **REPORTING,
        )

    @classmethod
    def check_lazy_status(cls, enabled=True, **kwargs):
        if not enabled:
            return []
        return [k for k in ("a", "b", "mask") if k in kwargs and kwargs[k] is None]

    @classmethod
    def execute(cls, a, b, fps=24.0, start_frame=0, frame_count=0, max_width=0, mask=None, enabled=True) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(ui={"filmcomp_compare": (None,)})
        for name, clip in (("A", a), ("B", b)):
            if clip.ndim != 4 or clip.shape[-1] not in (1, 3, 4) or min(clip.shape) < 1:
                raise ValueError(f"Compare Video: {name} needs a nonempty batch of grayscale, RGB or RGBA frames.")
        h, w = a.shape[1:3]
        if b.shape[1:3] != (h, w):
            raise ValueError(f"Compare Video: A is {w}×{h} and B is {b.shape[2]}×{b.shape[1]}. "
                             "Resize or crop them to the same size before comparing.")
        na, nb = len(a), len(b)
        end = max(na, nb) if min(na, nb) == 1 else min(na, nb)
        if not 0 <= start_frame < end:
            raise ValueError(f"Compare Video: start_frame must be between 0 and {end - 1}.")
        count = min(frame_count or end, end - start_frame)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None]
            mask = _frames(mask, start_frame + count, "Compare Video", "mask")
        width = min(max_width or w, w)
        height = max(1, round(h * width / w))
        folder = _save_pairs(a, b, mask, start_frame, count, width, height)

        result = {
            "subfolder": folder, "width": width, "height": height, "fps": fps, "count": count,
            "first": start_frame, "framesA": na, "framesB": nb, "mask": mask is not None, "resized": width != w,
        }
        return io.NodeOutput(ui={"filmcomp_compare": (result,)})


NODES = [CompareVideo]
