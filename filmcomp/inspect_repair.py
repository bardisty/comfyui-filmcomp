"""Inspect an edit in its working coordinates before committing it to an export."""
import cv2
import numpy as np

from comfy_api.latest import io

from .compare import _fingerprint, _first, _pixels, _publish, _save_preview, _validate_preview, _viewer_input
from .ops import REPORTING, _frames


def _inputs(mask, original, repaired, coverage, valid, first, count):
    inputs = dict(mask=mask, original=original, repaired=repaired, coverage=coverage, valid=valid)
    if mask is None:
        raise ValueError("Inspect Repair: connect the mask to inspect.")
    for key, value in inputs.items():
        if value is None:
            continue
        if key in ("original", "repaired"):
            if value.ndim != 4 or value.shape[-1] not in (1, 3, 4) or min(value.shape) < 1:
                raise ValueError(f"Inspect Repair: {key} needs grayscale, RGB or RGBA frames.")
        else:
            if value.ndim == 2:
                inputs[key] = value = value[None]
            if value.ndim != 3 or min(value.shape) < 1:
                raise ValueError(f"Inspect Repair: {key} needs a nonempty mask.")
        h, w = inputs["mask"].shape[1:]
        if value.shape[1:3] != (h, w):
            raise ValueError(f"Inspect Repair: {key} is {value.shape[2]}×{value.shape[1]} and mask is {w}×{h}. "
                             "Use the same size and camera coordinates for every input.")
    # A long mask track may accompany a shorter render. Stills can be held over an animated mask.
    lengths = [len(x) for x in (original, repaired) if x is not None and len(x) > 1]
    n = max(lengths) if lengths else max(len(x) for x in inputs.values() if x is not None)
    first = _first("Inspect Repair", first, n)
    count = min(n - first, count or n)
    return {k: _frames(x, first + count, "Inspect Repair", k) for k, x in inputs.items() if x is not None}, first, count


def _plane(tensor):
    return np.clip(tensor.detach().float().cpu().numpy(), 0, 1)


def _inspect(frame, threshold, width, height):
    """Measure before downsampling or quantizing. Keep flags independent, even where they overlap."""
    mask = _plane(frame["mask"])
    area = mask > 0.01
    h, w = mask.shape
    images = [frame[k] for k in ("original", "repaired") if k in frame]
    coverage = _plane(frame["coverage"]) if "coverage" in frame else None
    gaps = _plane(frame["valid"]) < 0.99 if "valid" in frame else np.zeros_like(area)
    outside = np.zeros_like(area)
    if coverage is not None:
        outside = area & (coverage <= 0.01)
    if len(images) == 2:
        a, b = (_plane(x[..., :3]) for x in images)
        changed = np.max(np.abs(a - b), axis=-1) > threshold / 255 + 1e-7
        outside |= changed & (coverage <= 0.01 if coverage is not None else ~area)
    issues = outside | gaps
    x, y, bw, bh = cv2.boundingRect((issues if issues.any() else area).astype(np.uint8))
    stats = dict(area=int(area.sum()), gaps=int(gaps.sum()), outside=int(outside.sum()),
                 box=[x / w, y / h, bw / w, bh / h])
    if coverage is not None:
        stats["coverage"] = int((coverage > 0.01).sum())

    def reduce(plane):
        if plane.shape == (height, width):
            return plane
        return cv2.resize(plane.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)

    # The last RGB tile stores the original soft mask, coverage and two independent flags.
    # Downsample each flag separately so even a single flagged input pixel remains visible.
    tiles = np.empty((height, width * (len(images) + 1), 3), np.uint8)
    for i, image in enumerate(images):
        tiles[:, i * width:(i + 1) * width] = _pixels(image, width, height)
    data = tiles[:, -width:]
    data[..., 2] = np.rint(reduce(mask) * 255)
    data[..., 1] = 0 if coverage is None else np.rint(reduce(coverage) * 255)
    data[..., 0] = (reduce(gaps) > 0) * 85 + (reduce(outside) > 0) * 170
    return tiles, stats


def _report(stats, first, inputs, threshold):
    def summarize(label, key):
        indices = [first + i for i, item in enumerate(stats) if item[key]]
        if not indices:
            return
        runs = []
        start = end = indices[0]
        for i in indices[1:]:
            if i != end + 1:
                runs.append((start, end))
                start = i
            end = i
        runs.append((start, end))
        frames = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs[:6])
        if len(runs) > 6:
            frames += " and more"
        lines.append(f"{label} on {'frame' if len(indices) == 1 else 'frames'} {frames}.")

    previous = None
    flagged = 0
    for item in stats:
        area = item["area"]
        item["empty"] = not area
        item["jump"] = bool(previous and area and max(previous, area) > 2 * min(previous, area))
        previous = area
        if item["empty"] or item["jump"] or item["gaps"] or item["outside"]:
            flagged += 1
    h, w = inputs["mask"].shape[1:]
    lines = [f"Checked {len(stats)} {'frame' if len(stats) == 1 else 'frames'} at {w} x {h}. "
             + (f"{flagged} flagged for review." if flagged else "No frames flagged.")]
    summarize("Empty mask", "empty")
    summarize("Mask area more than doubled or fell below half", "jump")
    summarize("Unfilled or partial clean plate", "gaps")
    summarize("Outside coverage" if "coverage" in inputs else "Changes outside the mask", "outside")
    if any(item["gaps"] for item in stats):
        lines.append("Check valid on the clean plate. Fill the remaining gaps before finishing.")
    if any(item["outside"] for item in stats):
        if "coverage" in inputs:
            lines.append("Check the coverage edge. Include the full matte and any cleanup or shadows.")
        else:
            lines.append("Connect coverage if the repair intentionally extends past the mask.")
    if "original" in inputs and "repaired" in inputs:
        lines.append(f"RGB change threshold {threshold} on a 0–255 scale.")
    return "\n".join(lines)


class InspectRepair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompInspectRepair", display_name="FilmComp: Inspect Repair", category="FilmComp/Write",
            search_aliases=["filmcomp", "inspect mask", "mask preview", "matte", "gaps", "coverage", "check repair"],
            description="Inspect a mask, check for gaps in a clean plate and find edits outside the export area. "
                        "Use aligned inputs. Jump to flagged frames in the temporary viewer.",
            inputs=[
                io.Mask.Input("mask", lazy=True, tooltip="The edit area. A still mask holds for the entire shot."),
                io.Image.Input("original", optional=True, lazy=True, tooltip="Before the repair. Connect both image "
                               "inputs to detect changed pixels outside the mask or coverage."),
                io.Image.Input("repaired", optional=True, lazy=True, tooltip="After the repair, in the same coordinates. "
                               "Use this alone to preview the mask over your work."),
                io.Mask.Input("coverage", optional=True, lazy=True, tooltip="Optional export area. Check for mask or "
                              "changed pixels outside this boundary. Use the same canvas as the images."),
                io.Mask.Input("valid", optional=True, lazy=True, tooltip="From Temporal Clean Plate. Values below "
                              "0.99 mark missing or partly recovered background."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, tooltip="Preview playback rate."),
                io.Int.Input("change_threshold", default=2, min=0, max=255, advanced=True,
                             tooltip="Flag changes outside the boundary above this many 8-bit levels in any RGB channel."),
                io.Int.Input("start_frame", default=0, min=0, advanced=True, tooltip="First frame to check, from zero. "
                             "Past the end of a short clip, the check starts at frame 0."),
                io.Int.Input("frame_count", default=0, min=0, advanced=True, tooltip="0 checks all remaining frames."),
                io.Int.Input("max_width", default=0, min=0, max=16384, advanced=True, tooltip="Limit temporary preview "
                             "width. Measurements always use the input resolution. 0 keeps the original size."),
                io.Boolean.Input("enabled", optional=True, force_input=True, default=True,
                                 tooltip="Disable inspection to skip all preview inputs."),
                _viewer_input(),
            ],
            outputs=[io.String.Output(display_name="report")], hidden=[io.Hidden.unique_id],
            is_output_node=True, **REPORTING,
        )

    @classmethod
    def fingerprint_inputs(cls, comparison=None, **kwargs):
        return _fingerprint(cls, comparison, kwargs)

    @classmethod
    def check_lazy_status(cls, enabled=True, **kwargs):
        if not enabled:
            return []
        return [k for k in ("mask", "original", "repaired", "coverage", "valid") if k in kwargs and kwargs[k] is None]

    @classmethod
    def execute(cls, mask, original=None, repaired=None, coverage=None, valid=None, fps=24.0, change_threshold=2,
                start_frame=0, frame_count=0, max_width=0, enabled=True, comparison=None):
        if not enabled:
            return io.NodeOutput("Inspection disabled.", ui={"filmcomp_compare": (None,), "text": ("Inspection disabled.",)})
        _validate_preview("Inspect Repair", fps, frame_count, max_width)
        asked = start_frame
        inputs, start_frame, count = _inputs(mask, original, repaired, coverage, valid, start_frame, frame_count)
        h, w = inputs["mask"].shape[1:]
        width = min(max_width or w, w)
        height = max(1, round(h * width / w))
        stats = [None] * count

        def render(index):
            frame = {key: value[start_frame + index] for key, value in inputs.items()}
            tiles, stats[index] = _inspect(frame, change_threshold, width, height)
            return tiles

        folder = _save_preview("Inspect Repair", "filmcomp_inspect_", render, count, w * h)
        report = _report(stats, start_frame, inputs, change_threshold)
        past = asked if asked != start_frame else None
        if past is not None:
            report = f"start_frame {past} is past the end, so this starts at frame 0.\n" + report
        _publish(cls, comparison, folder, count)
        result = dict(subfolder=folder.name, width=width, height=height, fps=fps, count=count, first=start_frame,
                      resized=width != w, past=past, inspection=dict(stats=stats, inputs=list(inputs), pixels=w * h))
        return io.NodeOutput(report, ui={"filmcomp_compare": (result,), "text": (report,)})


NODES = [InspectRepair]
