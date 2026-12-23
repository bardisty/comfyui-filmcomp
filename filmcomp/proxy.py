"""Decode working frames and retain a file reference for streaming source-size delivery."""

from array import array
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from itertools import chain, islice
import os

import av
import cv2
import numpy as np
import torch

import comfy.model_management
from comfy_api.latest import io, ui
from .camera import _margins, _native_frame, _pixel_scale, _shifted, _warp
from .ops import REPORTING, _Progress, _check_cancel, _edits

Source = io.Custom("FILMCOMP_SOURCE")
RESOLUTIONS = ["360p", "480p", "540p", "720p", "1080p"]
SOURCE_SIZE = "source"  # Finish Video puts this first in its own menu


@dataclass(frozen=True)
class PlateSource:
    path: str
    stamp: tuple
    size: tuple
    working: tuple
    count: int
    native: bool
    start_frame: int = 0
    to_end: bool = True
    start_pts: int | None = None
    timing_warning: str = ""


def _stamp(path):
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


def _edge(resolution):
    """The short edge a menu choice asks for, or None to keep the clip's own size."""
    return None if resolution == SOURCE_SIZE else int(resolution[:-1])


def _size(w, h, edge, prevent):
    if edge is None or (prevent and min(w, h) <= edge):
        return w, h
    scale = edge / min(w, h)
    return tuple(max(2, 2 * round(d * scale / 2)) for d in (w, h))


def _memory_size(nbytes):
    mib = nbytes / (1024 * 1024)
    return f"{mib:.1f} MiB" if mib < 1024 else f"{mib / 1024:.2f} GiB"


def _rotation(frame):
    return round(getattr(frame, "rotation", 0) / 90) % 4


def _float_rgb(frame, size, scaler=None):
    """The frame as float RGB in 0..1. swscale's integer conversion reads an 8-bit clip 1 to 2 codes too dark, and PyAV's
    flag for an accurate one is newer than the PyAV ComfyUI requires. ComfyUI's own loader goes through float too. A
    clip's frames share a scaler that is set up for one size. To convert them to a second size as well, pass another
    scaler, or each frame sets it up again twice, which takes about 70 ms."""
    reformat = partial(scaler.reformat, frame) if scaler else frame.reformat
    k = _rotation(frame)
    w, h = size[::-1] if k % 2 else size
    if (frame.width, frame.height) == (w, h):
        small = reformat(format="gbrpf32le")
    else:
        small = reformat(width=w, height=h, format="gbrpf32le", interpolation="LANCZOS")
    return np.rot90(np.clip(small.to_ndarray(), 0, 1), k)


def _rgb(frame, size):
    """The frame as 16-bit RGB."""
    return np.rint(_float_rgb(frame, size) * 65535).astype("<u2")


def _time(frame):
    return frame.pts * frame.time_base if frame.pts is not None and frame.time_base else None


@dataclass
class _Timeline:
    """Record presentation timestamps on the counting pass. A nominal rate cannot identify frame N."""

    rate: Fraction
    audio: bool
    origin: Fraction | None = None
    start: Fraction = Fraction(0)
    stop: Fraction | None = None
    warning: str = ""
    listed: int = 0          # the frame count the file states. It can be missing or wrong, so only progress bars use it
    pts: array = field(default_factory=lambda: array("q"), repr=False)

    def target(self, index):
        return self.pts[index] if self.pts else None

    def _off_grid(self, seconds, index, tick):
        # Matroska can round a fractional frame period to whole milliseconds.
        error = abs(seconds - index / self.rate)
        return error > tick or error * self.rate >= Fraction(1, 2)

    def select(self, frames, start, count, node):
        """Yield the selected frames, then finalize the rate and audio cuts in seconds from frame zero."""
        # Read one extra timestamp for the exclusive audio cut. Never convert skipped frames to RGB.
        end = start + count if count else None
        previous = None
        valid = True
        variable = False
        n = 0
        for i, frame in enumerate(frames):
            comfy.model_management.throw_exception_if_processing_interrupted()
            timestamp = _time(frame)
            if i == 0:
                self.origin = timestamp
            if timestamp is None or (previous is not None and timestamp <= previous):
                valid = False
            previous = timestamp
            if valid:
                elapsed = timestamp - self.origin
                variable = variable or self._off_grid(elapsed, i, frame.time_base)
            if i < start:
                continue
            if i == end:
                break
            if valid:
                if not n:
                    # Use the same rounding decision as a preceding range ending on this frame.
                    self.start = elapsed if variable else start / self.rate
                self.pts.append(frame.pts)
            n += 1
            yield frame
        else:
            if n and valid:
                # At EOF there is no next timestamp. The last frame may have a longer hold.
                duration = getattr(frame, "duration", 0)
                period = duration * frame.time_base if duration and duration > 0 else 1 / self.rate
                variable = variable or self._off_grid(period, 1, frame.time_base)
                elapsed += period
        if not n:
            if not start:
                raise ValueError(f"{node}: no video frames decoded.")
            raise ValueError(f"{node}: start_frame {start} is past the last frame.")
        if not valid:
            del self.pts[:]  # array.clear() is unavailable on Python 3.10 through 3.12.
            self.warning = ("WARNING: Frame timestamps are missing or out of order. "
                            "Audio timing uses the file's stated frame rate.")
        if variable and valid:
            self.rate = (n / (elapsed - self.start)).limit_denominator(1_000_000)
            self.stop = elapsed
            self.warning = (f"WARNING: Variable frame rate. Kept each frame once at {float(self.rate):.6g} fps. "
                            "Timing within the selection can shift. Convert to constant frame rate for exact sync.")
        else:
            self.start = start / self.rate
            self.stop = (start + n) / self.rate
        if not start and not count:
            self.stop = None  # An untrimmed load keeps the original audio tail.


@contextmanager
def _selection(path, start, count, node):
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"{node}: choose a file with a video stream.")
        video = container.streams.video[0]
        rate = video.average_rate or video.guessed_rate
        if not rate:
            raise ValueError(f"{node}: the clip has no frame rate.")
        timing = _Timeline(Fraction(rate), bool(container.streams.audio), listed=video.frames)
        yield timing.select(container.decode(video=0), start, count, node), timing


def _seek(container, stream, target):
    """Only seek to a timestamp observed at this frame index on the first pass."""
    try:
        container.seek(target, stream=stream)
        frames = container.decode(video=0)
        for frame in frames:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if frame.pts == target:
                return chain((frame,), frames)
            if frame.pts is None or frame.pts > target:
                break
    except av.FFmpegError:
        pass
    return None


@contextmanager
def _reread(path, start_frame, target):
    """Reopen a scanned selection for sampling or delivery, counting again if seeking fails."""
    with ExitStack() as stack:
        container = stack.enter_context(av.open(path))
        if start_frame and target is not None:
            frames = _seek(container, container.streams.video[0], target)
            if frames is not None:
                yield frames
                return
            # A failed seek leaves the demuxer in an unknown position.
            container = stack.enter_context(av.open(path))
        frames = container.decode(video=0)
        for _ in range(start_frame):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if next(frames, None) is None:
                break
        yield frames


def _audio_parts(path, origin, start_time, stop_time):
    """Keep only the requested samples. Decode from the audio origin to preserve codec priming and track offsets."""
    with av.open(path) as container:
        frames = container.decode(audio=0)
        first = next(frames, None)
        if first is None:
            return None
        sr = first.sample_rate
        layout, channels = first.layout.name, len(first.layout.channels)
        audio_start = _time(first)
        offset = round((audio_start - origin) * sr) if origin is not None and audio_start is not None else 0
        # Round absolute boundaries so adjacent selections share exactly one cut point.
        start = round(start_time * sr)
        stop = round(stop_time * sr) if stop_time is not None else None
        # A delayed track can start after the entire selection. Bound silence just like decoded audio.
        gap = (offset if stop is None else min(offset, stop)) - start
        while gap > 0:
            comfy.model_management.throw_exception_if_processing_interrupted()
            length = min(gap, 8192)
            yield sr, np.zeros((channels, length), dtype=np.float32), layout
            gap -= length
        # Packed samples: before 19.1, PyAV reads past the end of a planar frame with eight channels or more. That
        # crashes Python on 17 and 18, the newest versions for Python 3.10 and 3.11.
        resampler = av.AudioResampler(format="flt")
        pos = offset
        for frame in chain((first,), frames, (None,)):
            if stop is not None and pos >= stop:
                break
            comfy.model_management.throw_exception_if_processing_interrupted()
            for part in resampler.resample(frame):
                end = pos + part.samples
                if end > start and (stop is None or pos < stop):
                    lo = max(0, start - pos)
                    hi = stop - pos if stop is not None else None
                    yield sr, np.ascontiguousarray(part.to_ndarray().reshape(-1, channels)[lo:hi].T), layout
                pos = end


def _audio(path, origin, start_time, stop_time):
    sound = []
    for sr, part, layout in _audio_parts(path, origin, start_time, stop_time):
        sound.append(part)
    if not sound:
        return None
    audio = {"waveform": torch.from_numpy(np.concatenate(sound, axis=1))[None], "sample_rate": sr}
    if audio["waveform"].shape[1] > 2:
        audio["channel_layout"] = layout
    return audio


def _decode(path, edge, prevent, native, start_frame=0, frame_count=0):
    if start_frame < 0 or frame_count < 0:
        raise ValueError("Working Resolution: start_frame and frame_count must be zero or greater.")
    stamp = _stamp(path)
    frames = []
    with _selection(path, start_frame, frame_count, "Working Resolution") as (decoded, timing):
        expected = frame_count or max(0, timing.listed - start_frame)
        progress = _Progress(expected) if expected else None
        for frame in decoded:
            if not frames:
                size = (frame.width, frame.height)
                if _rotation(frame) % 2:
                    size = size[::-1]
                working = _size(*size, edge, prevent)
                if any(d % 2 for d in (size if native else working)):
                    raise ValueError("Working Resolution: delivery requires even dimensions. Crop the clip first.")
            frames.append(_rgb(frame, working))
            if progress is not None:
                progress.update()
    # Container frame counts can be missing or wrong. Release packed frames as the float batch fills.
    count = len(frames)
    images = torch.empty((count, working[1], working[0], 3), dtype=torch.float32, device="cpu")
    for i in reversed(range(count)):
        _check_cancel()
        rgb = frames.pop()
        np.divide(rgb, np.float32(np.iinfo(rgb.dtype).max), out=images[i].numpy())
    audio = _audio(path, timing.origin, timing.start, timing.stop) if timing.audio else None
    source = PlateSource(path, stamp, size, working, count, native, start_frame,
                         to_end=frame_count == 0 or count < frame_count, start_pts=timing.target(0),
                         timing_warning=timing.warning)
    return images, audio, float(timing.rate), source


def _video_path(video, node):
    if hasattr(video, "get_active_trim_window") and video.get_active_trim_window() == (0.0, 0.0):
        path = video.get_stream_source()
        if isinstance(path, (str, os.PathLike)):
            return os.fspath(path)
    raise ValueError(f"{node}: connect an untrimmed file directly from Load Video.")


def _export_size(src):
    """The size an export will have. It depends on what reaches Write Video, which this node can't see, so a scaled
    clip gets both answers."""
    if src.working == src.size:
        return "Source %dx%d, delivery %dx%d." % (*src.size, *src.working)
    larger = " For a larger one, raise working_resolution." if min(src.working) < min(src.size) else ""
    lines = ["Source %dx%d." % src.size]
    if src.native:
        lines += ["An export of the whole shot is %dx%d.%s" % (*src.working, larger),
                  "A repair with source and coverage connected to Write Video exports at %dx%d." % src.size]
    else:
        lines += ["Exports are %dx%d.%s" % (*src.working, larger),
                  "To export a repair at %dx%d, turn on deliver_at_source_resolution and connect source and coverage "
                  "to Write Video." % src.size]
    return "\n".join(lines)


class WorkingResolution(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompWorkingResolution", display_name="FilmComp: Working Resolution",
            category="FilmComp/Write",
            description="Load a whole clip or a frame range at working size. Variable rates are averaged. Connect "
                        "source to Write Video to composite the finished area over the same original frames at export.",
            search_aliases=["trim video", "frame range", "load video", "proxy"],
            inputs=[
                io.Video.Input("video", tooltip="One untrimmed file from Load Video."),
                io.Combo.Input("working_resolution", options=[*RESOLUTIONS, SOURCE_SIZE], default="720p",
                               tooltip="Short edge in pixels, and the size of a whole-shot export. Source keeps the "
                                       "clip's own size. The RAM estimate covers this node's image batch. "
                                       "Decoding and later nodes need additional memory."),
                io.Boolean.Input("prevent_upscaling", default=True, tooltip="Keep smaller clips at their original size."),
                io.Boolean.Input("deliver_at_source_resolution", default=True,
                                 tooltip="For repairs. With source and coverage connected, Write Video puts the finished "
                                         "area back on the full-size film. Whole-shot exports keep the working size."),
                io.Int.Input("start_frame", default=0, min=0, optional=True,
                             tooltip="First source frame to load, counting from 0. The output batch starts at 0."),
                io.Int.Input("frame_count", default=0, min=0, optional=True,
                             tooltip="Load this many frames and the matching audio. 0 loads through the end. "
                                     "Use a smaller count to reduce RAM usage."),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The selected frames at working size."),
                     io.Audio.Output(display_name="audio", tooltip="The sound of the same frames, for Write Video."),
                     io.Float.Output(display_name="fps", tooltip="The clip's frame rate, for Write Video."),
                     Source.Output(display_name="source", tooltip="Where the film is and which frames were read. Connect it to "
                                                                  "Write Video to export a repair at the film's size.")],
            **REPORTING,
        )

    @classmethod
    def execute(cls, video, working_resolution, prevent_upscaling, deliver_at_source_resolution,
                start_frame=0, frame_count=0):
        path = _video_path(video, "Working Resolution")
        result = _decode(path, _edge(working_resolution), prevent_upscaling, deliver_at_source_resolution,
                         start_frame, frame_count)
        src = result[-1]
        memory = _memory_size(result[0].nbytes)
        span = (f"Source frame {start_frame}." if src.count == 1 else
                f"Source frames {start_frame} to {start_frame + src.count - 1} ({src.count} loaded).")
        report = f"{span}\nWorking %dx%d ({memory}).\n" % src.working + _export_size(src)
        if start_frame:
            report += ("\nMasks from a separate file need the same frames. Cut them with Get Image from Batch, "
                       f"batch_index {start_frame} and length {src.count}.")
        if frame_count > src.count:
            report = f"WARNING: Requested {frame_count} frames. Only {src.count} remain.\n" + report
        if src.timing_warning:
            report = src.timing_warning + "\n" + report
        return io.NodeOutput(*result, ui=ui.PreviewText(report))


# A matte reaches past the coverage when a solid pixel of it (at least half its peak opacity in that frame, however
# translucent the element, or 0.25, so a shadow cast by an opaque body counts) lies where the frame is mostly plate, or
# when this share of its weight does, as with a wide soft edge. A soft edge of sigma 2 working pixels on a matte the
# size of the coverage puts about 2% there; sigma 3 puts about 5%
MATTE_PAST = 0.03


def _native_matte(matte, mask, transform, size, edge=None):
    """The matte at source size, as alpha for the native frame. The matte follows the finished frames (camera space,
    working size) and is scaled the same way. Outside the coverage the frame is the untouched plate, so alpha falls to
    0 there along the same feathered edge _native_frame blends with. Also returns the share of the matte's alpha that
    edge cuts, or 0 when the matte stays inside the coverage (see MATTE_PAST). The feathered edge reaches about 2
    working pixels past the coverage, so a matte that ends at the coverage's edge with a narrow soft edge doesn't count.
    `edge` is the blend a frame that fills the canvas exactly gets at its own border (_frame_edge)."""
    support = cv2.dilate((mask > 0.002).astype(np.float32), np.ones((5, 5), np.uint8))
    blurred = cv2.GaussianBlur(support, (5, 5), 1)
    mix = _warp(blurred, transform, size, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    scaled = np.clip(cv2.resize(matte, size, interpolation=cv2.INTER_LINEAR), 0, 1)
    alpha = scaled * mix
    total = scaled.sum(dtype=np.float64)
    peak = float(scaled.max())
    if total <= 0:
        return alpha, 0.0
    # at the frame's own border the warp pulls the blend down even where the coverage is full, as much as it would for
    # a frame that fills the canvas exactly: that isn't the matte reaching past the coverage. A frame a camera move takes
    # past the canvas loses more than that, and counts, as does a pixel a small move takes from mostly covered to mostly
    # plate
    if edge is None:
        plate = mix < 0.5
    else:
        plate = (mix < 0.5 * np.maximum(edge, 1e-6)) | ((mix < 0.5) & (edge >= 0.5))
    # solid: at least half the matte's own peak in this frame, so a translucent element or a fade counts as an opaque
    # one would, or 0.25, so a shadow beside an opaque body does. A matte fainter than 0.05 everywhere is judged by its
    # weight alone
    solid = np.any((scaled > min(0.5 * peak, 0.25)) & plate) if peak >= 0.05 else False
    if not (solid or (scaled * plate).sum(dtype=np.float64) >= MATTE_PAST * total):
        return alpha, 0.0
    return alpha, float(1 - alpha.sum(dtype=np.float64) / total)


def _frame_edge(working, scale, size):
    """The blend at source size of a working-size frame that fills the canvas exactly: 1 inside, less at the border
    pixels the warp pulls toward the zero outside."""
    return _warp(np.ones(working[::-1], np.float32), scale, size, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)


def _check_coverage(source, coverage, tracked):
    """Stop if a clip that was scaled down can't go back to its own size. Without a track the coverage has to be the size
    of the frames; with one it can also be on the stabilized canvas, whose size only the track knows."""
    if coverage is None:
        raise ValueError("Write Video: to write at the source's size, connect coverage: the mask of everything the "
                         "workflow changed. Or turn off deliver_at_source_resolution on Working Resolution.")
    if not tracked and tuple(coverage.shape[1:]) != source.working[::-1]:
        raise ValueError("Write Video: coverage is %dx%d, but the images are %dx%d. If the coverage is on a "
                         "stabilized canvas, connect its camera track."
                         % (coverage.shape[2], coverage.shape[1], *source.working))


# The finished frames keep a soft edge of about 2 working pixels past the coverage, so an edit that ends a little beyond
# it isn't lost
COVERAGE_RIM = np.ones((9, 9), np.uint8)


def _lost_share(film, finished, mask, restore):
    """The share of a frame's edit that lies outside the coverage, where the export shows the original film. The frames
    are at working size, and restore takes the mask from the stabilized canvas to them."""
    edited = _edits(film, finished)
    if not edited.any():
        return 0.0
    mask = _warp(mask, restore, film.shape[1::-1], cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    covered = cv2.dilate((mask > 0.002).astype(np.uint8), COVERAGE_RIM) > 0
    return float((edited & ~covered).sum() / edited.sum())


def _delivery(source, images, track, coverage, ground_mask, replace_ground, monochrome, matte=None):
    """Return a fresh iterator for each encode. Only the current plate frame is composited at full size. With
    alpha=True each frame also carries the matte as a fourth channel, and chunks.cut records, frame by frame, the share
    of the matte cut where it reaches past the coverage. chunks.lost does the same for the edit. With no track the
    coverage lies on the frames themselves. The images can end before the source does, as when a render is shorter than
    its film."""
    w, h = source.size
    pw, ph = source.working
    n = images.shape[0]
    _check_coverage(source, coverage, track is not None)
    if tuple(images.shape[1:3]) != (ph, pw) or n > source.count:
        raise ValueError("Write Video: images are %d frames of %dx%d, but Working Resolution gave %d of %dx%d. Connect "
                         "the finished frames of the shot that source comes from."
                         % (n, images.shape[2], images.shape[1], source.count, pw, ph))
    if track is None:
        track = {"width": pw, "height": ph, "matrices": [np.eye(3)] * n}
    elif (track["width"], track["height"]) != (pw, ph) or len(track["matrices"]) != source.count:
        raise ValueError("Write Video: source, restored frames and track must describe the same shot.")
    ox, oy, mw, mh = _margins(track, "Write Video")
    if coverage.shape[1:] == (ph, pw):
        ox = oy = 0
    elif coverage.shape[1:] != (mh, mw):
        raise ValueError("Write Video: coverage must match the stabilized canvas.")
    if len(coverage) != 1 and len(coverage) < n:
        raise ValueError("Write Video: supply one coverage mask or one per frame.")
    if replace_ground and (ground_mask is None or ground_mask.shape[1:] != coverage.shape[1:]
                           or (len(ground_mask) != 1 and len(ground_mask) < n)):
        raise ValueError("Write Video: supply a matching ground mask when replacing the ground.")
    scale = _pixel_scale(w / pw, h / ph)
    cut, lost = {}, {}

    def gray(rgb):
        return (rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]

    def chunks(alpha=False):
        if _stamp(source.path) != source.stamp:
            raise ValueError("Write Video: source file changed. Reload the clip.")
        edge = _frame_edge((pw, ph), scale, (w, h)) if alpha else None
        scaler = av.video.reformatter.VideoReformatter()
        with _reread(source.path, source.start_frame, source.start_pts) as decoded:
            count = 0
            for t, frame in enumerate(islice(decoded, n)):
                count += 1
                raw = _rgb(frame, source.size)
                plate = raw.astype(np.float32)
                plate *= 1 / np.iinfo(raw.dtype).max
                if monochrome:
                    plate = gray(plate)
                mask = coverage[t % len(coverage)].float().cpu().numpy()
                if replace_ground:
                    mask = np.maximum(mask, ground_mask[t % len(ground_mask)].float().cpu().numpy())
                restore = np.linalg.inv(_shifted(track, t, ox, oy))
                transform = scale @ restore
                finished = images[t, ..., :3].float().cpu().numpy()
                film = np.ascontiguousarray(_float_rgb(frame, source.working, scaler))
                lost[t] = _lost_share(np.repeat(gray(film), 3, axis=2) if monochrome else film, finished, mask, restore)
                rgb = _native_frame(plate, finished, mask, transform)
                if alpha:
                    a, cut[t] = _native_matte(matte[t].float().cpu().numpy(), mask, transform, (w, h), edge)
                    rgb = np.concatenate([rgb, a[..., None].astype(np.float32)], axis=2)
                np.rint(rgb * 65535, out=rgb)
                yield rgb.astype("<u2")[None]
                del plate, raw, rgb
            if count != n:
                raise ValueError("Write Video: source ended early.")
            if source.to_end and n == source.count and next(decoded, None) is not None:
                raise ValueError("Write Video: unexpected extra source frames.")
    chunks.cut, chunks.lost = cut, lost
    return chunks
