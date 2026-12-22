"""Pre-run image RAM estimates for Working Resolution. Never load a frame batch here."""

import asyncio
from functools import lru_cache
from pathlib import Path
import struct

import av
import torch

import comfy.model_management
import folder_paths
from .proxy import RESOLUTIONS, SOURCE_SIZE, _edge, _memory_size, _size, _stamp


def _input_file(name):
    """Only probe local videos under ComfyUI/input, including uploads in subfolders."""
    root = Path(folder_paths.get_input_directory()).resolve()
    name = name.removesuffix(" [input]").replace("\\", "/")
    if not name or name.startswith("/") or ":" in name or ".." in name.split("/"):
        raise ValueError
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError
    if not folder_paths.filter_files_content_types([path.name], ["video"]):
        raise ValueError
    return path


@lru_cache(maxsize=64)
def _probe(path, stamp):
    """Cache metadata by file revision. FFmpeg gets an open file, with external protocols disabled."""
    with path.open("rb") as file, av.open(file, options={"protocol_whitelist": "none"}) as container:
        if not container.streams.video:
            raise ValueError
        video = container.streams.video[0]
        codec = video.codec_context
        w, h = codec.width, codec.height
        if not w or not h:
            raise ValueError
        # A quarter turn swaps the displayed dimensions, but leaves the byte count unchanged.
        matrix = getattr(codec, "coded_side_data", {}).get("display_matrix")
        if matrix and len(matrix) >= 8:
            x, y = struct.unpack_from("=ii", matrix)
            if abs(y) > abs(x):
                w, h = h, w
        if video.frames > 0:
            return w, h, video.frames, False
        rate = video.average_rate or video.guessed_rate
        duration = (video.duration * video.time_base if video.duration and video.time_base
                    else (container.duration or 0) / av.time_base)
        count = round(duration * rate) if rate and duration > 0 else 0
        return w, h, count or None, True


def _frame_bytes(size):
    return size[0] * size[1] * 3 * 4  # RGB float32


def _suggest(w, h, edge, prevent, count, size, available):
    # Aim for at most half the available RAM, leaving space for decoding and more image operations.
    budget = available // 2
    choices = []
    for option in reversed(RESOLUTIONS):
        smaller = int(option[:-1])
        if smaller < edge and _frame_bytes(_size(w, h, smaller, prevent)) * count <= budget:
            choices.append(option)
            break
    limit = budget // _frame_bytes(size)
    if limit:
        choices.append(f"frame_count {limit}")
    if choices:
        return "Try " + " or ".join(choices) + "."
    return "Free RAM or try a lower resolution."


def _estimate(metadata, resolution, prevent, start, count, available, native=False):
    w, h, total, approximate = metadata
    edge = _edge(resolution)
    size = _size(w, h, edge, prevent)
    # The run would stop on the first frame. See _decode.
    if any(d % 2 for d in ((w, h) if native else size)):
        return {"warning": f"The clip is {w}×{h}. Video needs an even width and height.",
                "suggestion": "Crop it by a pixel first."}
    details = {"available": _memory_size(available) if available is not None else None}
    if total is not None and start >= total:
        return {"notice": f"The file reports {total} frames. Try start_frame 0 to {total - 1}."}
    if not total and not count:
        return {"notice": "Unknown clip length. Set frame_count to estimate RAM."}
    if total is None:
        prefix = "Up to "
    else:
        remaining = total - start
        if count > remaining:
            details["notice"] = ("Only 1 frame remains." if remaining == 1 else
                                 f"Only {remaining} frames remain.")
        count = min(count or remaining, remaining)
        prefix = "About " if approximate else ""
    needed = _frame_bytes(size) * count
    frames = f"{prefix}{count} frame{'s' if count != 1 else ''}"
    details.update(memory=_memory_size(needed), selection=f"{frames} at {size[0]}×{size[1]}")
    # _decode holds packed uint16 frames when it allocates the float32 batch.
    if available is not None and needed + needed // 2 >= available:
        details["warning"] = ("Image batch exceeds available RAM." if needed > available else
                              "Decoding may exceed available RAM.")
        details["suggestion"] = _suggest(w, h, min(w, h) if edge is None else edge, prevent, count, size, available)
    return details


def _preview(query):
    resolution = query["working_resolution"]
    prevent = query["prevent_upscaling"]
    start, count = int(query["start_frame"]), int(query["frame_count"])
    if (resolution not in (*RESOLUTIONS, SOURCE_SIZE) or prevent not in ("true", "false")
            or min(start, count) < 0 or max(start, count) > 2**53 - 1):
        raise ValueError
    path = _input_file(query["file"])
    metadata = _probe(path, _stamp(path))
    try:
        available = comfy.model_management.get_free_memory(torch.device("cpu"))
    except (OSError, RuntimeError):
        # The size estimate is still useful on systems that cannot report available memory.
        available = None
    native = query.get("deliver_at_source_resolution") == "true"
    return _estimate(metadata, resolution, prevent == "true", start, count, available, native)


def register_routes(routes):
    from aiohttp import web

    @routes.get("/filmcomp/working-memory")
    async def working_memory(request):
        try:
            result = await asyncio.to_thread(_preview, dict(request.query))
        except (KeyError, ValueError, OSError, av.FFmpegError, OverflowError):
            result = {"notice": "Cannot estimate RAM. Check the input video."}
        return web.json_response(result, headers={"Cache-Control": "no-store"})
