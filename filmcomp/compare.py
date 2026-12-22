"""A temporary, frame-accurate A/B viewer. One PNG carries both pictures and the optional mask."""
from collections import OrderedDict
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .ops import REPORTING, _frames, _map_pool


def _viewer_input():
    return io.Custom("FILMCOMP_VIEWER").Input("comparison", optional=True, extra_dict={"socketless": True})


def _validate_preview(node, fps, frame_count, max_width):
    if frame_count < 0:
        raise ValueError(f"{node}: frame_count must be zero or greater.")
    if max_width < 0:
        raise ValueError(f"{node}: max_width must be zero or greater.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{node}: fps must be positive and finite.")


def _first(node, start, end):
    """The first frame to preview. Past the end of a short clip, show the clip from frame 0 instead of failing the run:
    the frames are finished by then, and the examples start late to skip a soft opening."""
    if start < 0:
        raise ValueError(f"{node}: start_frame must be zero or greater.")
    return start if start < end else 0


# The browser gives each mounted viewer a separate identity. API prompts can
# omit it and use the ComfyUI node ID. Neither value is ever used as a path.
_previews = OrderedDict()
_lock = Lock()
_MAX_VIEWERS = 64


@dataclass
class _Preview:
    token: str = field(default_factory=lambda: uuid4().hex)
    published: str | None = None
    controls: dict | None = None
    directory: Path | None = None
    count: int = 0

    def complete(self):
        try:
            files = set(os.listdir(self.directory))
        except OSError:
            return False
        return all(f"{i}.png" in files for i in range(self.count))


def _preview(cls, comparison):
    uid = getattr(cls.hidden, "unique_id", None)
    if uid is None:
        return None
    key = (folder_paths.get_temp_directory(), cls.__name__, uid, (comparison or "").partition(":")[0])
    if key in _previews:
        _previews.move_to_end(key)
    else:
        _previews[key] = _Preview()
        if len(_previews) > _MAX_VIEWERS:
            _, oldest = _previews.popitem(last=False)
            if oldest.directory:
                shutil.rmtree(oldest.directory, ignore_errors=True)
    return _previews[key]


def _fingerprint(cls, comparison, inputs):
    # ComfyUI supplies constants here, with None in place of linked tensors.
    controls = {k: v for k, v in inputs.items() if isinstance(v, (int, float, bool, str))}
    with _lock:
        preview = _preview(cls, comparison)
        if preview is None:
            return float("nan")
        # Returning to a previous range must not replay its deleted folder.
        if controls != preview.controls or (preview.directory and not preview.complete()):
            preview.token = uuid4().hex
            preview.controls = controls
        return preview.token


def _publish(cls, comparison, directory, count):
    with _lock:
        preview = _preview(cls, comparison)
        if preview is None:
            return
        previous = preview.directory
        # Changed upstream images can replace a set under identical controls.
        # Retire that cache key too, without invalidating every subsequent Run.
        current = preview.token
        if preview.published == current:
            preview.token = uuid4().hex
        preview.published = current
        preview.directory, preview.count = directory, count
    if previous:
        shutil.rmtree(previous, ignore_errors=True)


def _pixels(frame, width, height, mask=False):
    x = frame.detach().float().cpu().numpy()
    if not mask:
        x = x[..., :3]
    if x.shape[:2] != (height, width):
        enlarge = x.shape[0] * x.shape[1] < width * height
        method = cv2.INTER_LINEAR if mask else cv2.INTER_CUBIC if enlarge else cv2.INTER_AREA
        x = cv2.resize(x, (width, height), interpolation=method)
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
    return directory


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
                io.Image.Input("b", display_name="B", lazy=True,
                               tooltip="After. Match A's timing. A different size is scaled to the larger clip."),
                io.Mask.Input("mask", optional=True, lazy=True,
                              tooltip="Optional yellow overlay. One mask or one per frame, aligned with the inputs."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, tooltip="Shared playback rate."),
                io.Int.Input("start_frame", default=0, min=0, advanced=True, tooltip="First frame to compare, from zero. "
                             "Past the end of a short clip, the preview starts at frame 0."),
                io.Int.Input("frame_count", default=0, min=0, advanced=True,
                             tooltip="Compare this many frames, or 0 for all remaining pairs."),
                io.Int.Input("max_width", default=0, min=0, max=16384, advanced=True,
                             tooltip="0 keeps native pixels. A smaller width reduces disk use and playback bandwidth."),
                io.Boolean.Input("enabled", optional=True, force_input=True, default=True,
                                 tooltip="When off, skip both image branches and the mask."),
                _viewer_input(),
            ],
            outputs=[], hidden=[io.Hidden.unique_id], is_output_node=True, **REPORTING,
        )

    @classmethod
    def fingerprint_inputs(cls, comparison=None, **kwargs):
        return _fingerprint(cls, comparison, kwargs)

    @classmethod
    def check_lazy_status(cls, enabled=True, **kwargs):
        if not enabled:
            return []
        return [k for k in ("a", "b", "mask") if k in kwargs and kwargs[k] is None]

    @classmethod
    def execute(cls, a, b, fps=24.0, start_frame=0, frame_count=0, max_width=0, mask=None, enabled=True,
                comparison=None) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(ui={"filmcomp_compare": (None,)})
        _validate_preview("Compare Video", fps, frame_count, max_width)
        for name, clip in (("A", a), ("B", b)):
            if clip.ndim != 4 or clip.shape[-1] not in (1, 3, 4) or min(clip.shape) < 1:
                raise ValueError(f"Compare Video: {name} needs a nonempty batch of grayscale, RGB or RGBA frames.")
        (ha, wa), (hb, wb) = a.shape[1:3], b.shape[1:3]
        # Model sizes round to multiples of 16 or 32, so an upscale can differ slightly in aspect.
        # A larger gap means a different crop, and stretching it would misalign the wipe.
        if abs(wa / ha - wb / hb) > 0.05 * min(wa / ha, wb / hb):
            raise ValueError(f"Compare Video: A is {wa}×{ha} and B is {wb}×{hb}. "
                             "Crop them to the same aspect ratio before comparing.")
        # Show the larger clip at native size and scale the other to match it.
        h, w = (ha, wa) if wa * ha >= wb * hb else (hb, wb)
        scaled = None
        for name, cw, ch in (("A", wa, ha), ("B", wb, hb)):
            if (cw, ch) != (w, h):
                scaled = {"clip": name, "width": cw, "height": ch}
        na, nb = len(a), len(b)
        end = max(na, nb) if min(na, nb) == 1 else min(na, nb)
        asked, start_frame = start_frame, _first("Compare Video", start_frame, end)
        count = min(frame_count or end, end - start_frame)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None]
            mask = _frames(mask, start_frame + count, "Compare Video", "mask")
        width = min(max_width or w, w)
        height = max(1, round(h * width / w))
        folder = _save_pairs(a, b, mask, start_frame, count, width, height)
        _publish(cls, comparison, folder, count)

        result = {
            "subfolder": folder.name, "width": width, "height": height, "fps": fps, "count": count,
            "first": start_frame, "framesA": na, "framesB": nb, "mask": mask is not None, "resized": width != w,
            "scaled": scaled, "past": asked if asked != start_frame else None,
        }
        return io.NodeOutput(ui={"filmcomp_compare": (result,)})


NODES = [CompareVideo]
