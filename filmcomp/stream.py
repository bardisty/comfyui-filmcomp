"""Finish a file with the same shot-wide measurements as Finish Shot and a bounded frame window."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
import json
import logging
import math
import os
from pathlib import Path
import shutil
from time import sleep
from uuid import uuid4

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io, ui

from . import film_grain, profile as profiles, profile_grain, proxy, write
from .finish import _frame_count, finish_controls
from .motion import MatchMotionBlur, _flow_scale
from .profile_io import FilmProfile, validate


def _chunk_size(w, h, requested):
    if requested:
        return requested
    try:
        free = comfy.model_management.get_free_memory(torch.device("cpu"))
    except (OSError, RuntimeError):
        free = None
    # Leave most RAM to decoders, encoders, flow, measurements, other nodes and the OS.
    # Budget for two RGB float batches (the original is needed for a partial mix) and neighbors.
    budget = min(free // 4, 2**30) if free is not None else 2**28
    return max(1, min(64, budget // (w * h * 12 * 2) - 2))


@dataclass(frozen=True)
class _Clip:
    path: str
    stamp: tuple
    start: int
    shape: tuple
    timing: proxy._Timeline
    grade: object = None
    lens: object = None
    motion: bool = False

    def __len__(self):
        return self.shape[0]

    @classmethod
    def scan(cls, video, resolution, start=0, count=0, *, reference=False):
        path = proxy._video_path(video, "Finish Video")
        stamp = proxy._stamp(path)
        # Count decoded frames, even when the container omits the count or has a stale index.
        # This pass keeps no RGB frames and fixes the sample positions and audio cut for all later reads.
        n = 0
        with proxy._selection(path, start, count, "Finish Video") as (frames, timing):
            for frame in frames:
                if not n:
                    w, h = frame.width, frame.height
                    if proxy._rotation(frame) % 2:
                        w, h = h, w
                    if resolution != "source":
                        w, h = proxy._size(w, h, int(resolution[:-1]), True)
                    if not reference and (w % 2 or h % 2):
                        raise ValueError(f"Finish Video: the render is {w}x{h}. Choose a smaller resolution or "
                                         "crop the render to even dimensions.")
                n += 1
        return cls(path, stamp, start, (n, h, w, 3), timing)

    def reread(self, first=0):
        return proxy._reread(self.path, self.start + first, self.timing.target(first))

    def check_file(self):
        if proxy._stamp(self.path) != self.stamp:
            raise ValueError("Finish Video: the video changed during processing. Run again.")

    def _fill(self, window, frames):
        for dest in window:
            comfy.model_management.throw_exception_if_processing_interrupted()
            frame = next(frames, None)
            if frame is None:
                raise ValueError("Finish Video: unexpected end of video. Check the input file.")
            rgb = proxy._rgb(frame, (self.shape[2], self.shape[1]))
            np.divide(rgb, np.float32(65535), out=dest.numpy())

    def _process(self, window, left, count):
        if self.grade is not None:
            for batch in profiles._batches(window, progress=False):
                self.grade(batch)
        if self.lens is not None:
            profiles._apply_lens(window, self.lens, 1.0, progress=False)
        if self.motion:
            MatchMotionBlur.blur(window, shutter=0.5, samples=9, min_motion=2.0, inplace=True,
                                 keep=(left, left + count))
        return window[left:left + count]

    @contextmanager
    def samples(self):
        with ExitStack() as stack:
            yield _Samples(self, stack)

    def batches(self, step, strength, add_grain):
        """Reuse one window. Save both raw frames across each join before any in-place operations."""
        self.check_file()
        window = torch.empty((step + 2 * self.motion, *self.shape[1:]), dtype=torch.float32, device="cpu")
        carry = None
        with self.reread() as frames:
            for start in range(0, len(self), step):
                count = min(step, len(self) - start)
                left = int(self.motion and start > 0)
                right = int(self.motion and start + count < len(self))
                batch = window[:left + count + right]
                if carry is not None:
                    batch[:2].copy_(carry)
                self._fill(batch[2 * left:], frames)
                carry = batch[-2:].clone() if right else None
                if 0 < strength < 1:
                    original = batch[left:left + count].clone()
                out = self._process(batch, left, count)
                if add_grain is not None:
                    add_grain(out, start)
                if 0 < strength < 1:
                    profiles._mix(original, out, strength, None)
                    del original
                yield out
        self.check_file()


class _Samples:
    """Read shot-wide measurement samples in order. Seek only for large gaps or a new pass."""

    def __init__(self, clip, stack):
        self.clip = clip
        self.shape = clip.shape
        self.stack = stack
        self.frames = None
        self.pos = 0

    def __len__(self):
        return len(self.clip)

    def read(self, start, count):
        clip = self.clip
        left = int(clip.motion and start > 0)
        right = int(clip.motion and start + count < len(clip))
        first = start - left
        if self.frames is None or not 0 <= first - self.pos <= 96:
            self.stack.close()
            self.frames = self.stack.enter_context(clip.reread(first))
        else:
            for _ in range(first - self.pos):
                comfy.model_management.throw_exception_if_processing_interrupted()
                next(self.frames, None)
        window = torch.empty((left + count + right, *self.shape[1:]), dtype=torch.float32, device="cpu")
        clip._fill(window, self.frames)
        self.pos = first + len(window)
        return clip._process(window, left, count)


def _fit(clip, profile, strength, tone, color, optics, motion_blur, grain, stock, seed, lines):
    """Measure the graded render for optics, then the blurred render for missing grain, only once."""
    if not strength:
        lines.append("Finish bypassed.")
        return clip, None
    if profile is not None:
        with clip.samples() as samples:
            grade = profiles._grade_fit(samples, profile, float(tone), 0.5 if color else 0.0, lines)
        clip = replace(clip, grade=grade)
        if optics:
            with clip.samples() as samples:
                lens, info = profiles._lens_fit(samples, profile)
            lines.extend(info)
            clip = replace(clip, lens=lens)
    elif tone or color or optics:
        lines.append("Tone, color and optics need a reference or profile.")
    if motion_blur:
        if len(clip) < 3:
            lines.append("Motion blur skipped. It needs at least 3 frames.")
        elif _flow_scale(*clip.shape[1:3]) is None:
            lines.append("Motion blur skipped. Frames are too small for optical flow.")
        else:
            clip = replace(clip, motion=True)
            lines.append("Motion blur with a 180-degree shutter.")
    if not grain:
        return clip, None
    if profile is None:
        preset, _ = film_grain.stock_grain(stock, *clip.shape[1:3], comfy.model_management.get_torch_device())
        lines.append(f"Added stock grain from {stock}, seed {seed}.")

        def add_grain(batch, start):
            film_grain.add_grain(batch, preset, seed, 1.0, 1.0, 1.0, inplace=True, offset=start)

    else:
        if not profile["grain"]:
            lines.append("Grain skipped. No grain data in the profile.")
            return clip, None
        with clip.samples() as samples:
            apply, report = profile_grain.fit_missing(samples, profile["grain"], profile["grain_mode"] == "moving",
                                                      1.0, seed)
        lines.append(report)
        if apply is None:
            return clip, None

        def add_grain(batch, start):
            for image in batch:
                apply(image)

    return clip, add_grain


def _retry_locked(operation, *args):
    """Windows scanners and previewers can briefly hold a file open after encoding."""
    delays = iter((0.05, 0.1, 0.2, 0.4, 0.8))
    while True:
        try:
            return operation(*args)
        except OSError as exc:
            delay = next(delays, None)
            if getattr(exc, "winerror", None) not in (32, 33) or delay is None:
                raise
            sleep(delay)


def _move(source, target):
    if os.path.lexists(target):
        raise FileExistsError(f"Finish Video: {target} already exists. Choose a new filename prefix.")
    source.rename(target)


def _publish(root, names):
    """Keep a finished encode recoverable if any file cannot move to its final name."""
    moved = []
    try:
        for name in names:
            _retry_locked(_move, root / name, root.parent / name)
            moved.append(name)
    except OSError as exc:
        remaining = []
        for previous in reversed(moved):
            try:
                _retry_locked(_move, root.parent / previous, root / previous)
            except OSError:
                remaining.append(str(root.parent / previous))
        message = (f"Finish Video: could not move {name} into the output folder. {exc.strerror or exc}\n"
                   f"Recover the encoded files from {root}.")
        if remaining:
            message += "\nFiles already in the output folder: " + ", ".join(remaining)
        raise OSError(message) from exc


@contextmanager
def _staging(output, names):
    # Recent Python versions give TemporaryDirectory a private ACL on Windows.
    # A rename keeps that ACL, so inherit the output folder's permissions here.
    output = Path(output)
    if any(os.path.lexists(output / name) for name in names):
        raise FileExistsError("Finish Video: an output already exists. Choose a new filename prefix.")
    root = output / f".filmcomp-{uuid4().hex}"
    root.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield root
    except BaseException:
        # A cancelled or failed encode is incomplete. Preserve its original error even if cleanup fails.
        try:
            _retry_locked(shutil.rmtree, root)
        except OSError as exc:
            logging.warning("Finish Video: could not clean up incomplete files in %s: %s", root, exc)
        raise
    # A failed publish must leave the complete files available for recovery.
    _publish(root, names)
    try:
        _retry_locked(root.rmdir)
    except OSError as exc:
        logging.warning("Finish Video: could not remove empty folder %s: %s", root, exc)


def _export(clip, step, strength, add_grain, sound, prefix, fmt, review_copy, hidden, embed_workflow, status):
    n, h, w = clip.shape[:3]
    rate = f"{clip.timing.rate.numerator}/{clip.timing.rate.denominator}"
    out_dir = folder_paths.get_output_directory()
    full, name, counter, sub, _ = folder_paths.get_save_image_path(prefix, out_dir, w, h)
    base = f"{name}_{counter:05d}_"
    ext = write.FORMATS[fmt]["ext"]
    master = base + "." + ext
    review = base + "review.mp4" if review_copy and ext != "mp4" else None
    side = write.sidecar(master, review, n, w, h, rate, fmt, getattr(hidden, "prompt", None),
                         workflow=write.workflow_of(hidden))
    side.update(start_frame=clip.start, chunk_size=step)
    progress = comfy.utils.ProgressBar(n)

    def chunks():
        done = 0
        total = math.ceil(n / step)
        for index, batch in enumerate(clip.batches(step, strength, add_grain), 1):
            for frame in batch:
                comfy.model_management.throw_exception_if_processing_interrupted()
                yield frame[None].clamp(0, 1).mul_(65535).round_().numpy().astype("<u2")
            done += len(batch)
            progress.update_absolute(done)
            status(f"Chunk {index} of {total} complete. {_frame_count(n - done)} remaining.")

    # Publish the master last so its appearance signals that the other files are in place.
    metadata = base + ".json"
    with _staging(full, [name for name in (review, metadata, master) if name]) as root:
        with closing(chunks()) as frames, closing(sound) as audio:
            write._encode("Finish Video", str(root / master), frames, w, h, rate, write.FORMATS[fmt],
                          audio_parts=audio, review=str(root / review) if review else None,
                          tags=write.workflow_tags(hidden) if embed_workflow else None)
        (root / metadata).write_text(json.dumps(side, indent=1, ensure_ascii=False, default=str), encoding="utf8")
        comfy.model_management.throw_exception_if_processing_interrupted()
    return os.path.relpath(Path(full) / master, out_dir), review, sub


class FinishVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompFinishVideo", display_name="FilmComp: Finish Video", category=write.CATEGORY,
            search_aliases=["filmcomp", "chunked video", "long shot", "low memory", "stream video", "finish shot"],
            description="Finish and write one continuous shot in chunks. Connect Load Video directly. "
                        "The look is measured once and the file is written without a full image batch.",
            inputs=[
                io.Video.Input("video", tooltip="One render directly from Load Video. Variable rates are averaged "
                                               "over the selected frames."),
                io.Video.Input("reference", optional=True, tooltip="Optional second Load Video for the film look. "
                               "Samples the whole reference. Leave empty when using a profile."),
                FilmProfile.Input("profile", optional=True, tooltip="From Analyze Film or Load Film Profile. "
                                  "Use instead of a reference video."),
                io.Combo.Input("working_resolution", options=["source", *proxy.RESOLUTIONS], default="1080p",
                               tooltip="Cap the short edge for processing and export. Never enlarges the video. "
                                       "Source keeps the original dimensions and needs more memory."),
                io.Int.Input("chunk_size", default=0, min=0, max=256,
                             tooltip="Frames to finish together. 0 chooses a size from available system RAM. "
                                     "Lower this to use less RAM. Even 1 keeps motion continuous."),
                io.Int.Input("start_frame", default=0, min=0, tooltip="First render frame, counting from zero."),
                io.Int.Input("frame_count", default=0, min=0, tooltip="Total frames to export. 0 runs to the end."),
                *finish_controls(),
                io.Boolean.Input("include_audio", default=True, tooltip="Keep audio from the selected render range."),
                io.String.Input("filename_prefix", default="video/finished", tooltip=write.PREFIX_TIP),
                io.Combo.Input("format", options=[key for key, spec in write.FORMATS.items() if "alpha" not in spec],
                               default=next(iter(write.FORMATS)), tooltip="Master format, with BT.709 color tags."),
                io.Boolean.Input("review_copy", default=True, tooltip="Also encode an H.264 review in the same pass."),
                io.Boolean.Input("embed_workflow", default=True, optional=True, tooltip=write.EMBED_TIP),
            ],
            outputs=[io.String.Output(display_name="path"), io.String.Output(display_name="report")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo, io.Hidden.unique_id], is_output_node=True,
        )

    @classmethod
    def validate_inputs(cls, filename_prefix=None):
        return write.prefix_error(filename_prefix) or True

    @classmethod
    def execute(cls, video, working_resolution="1080p", chunk_size=0, start_frame=0, frame_count=0,
                strength=1.0, tone=True, color=True, optics=True, motion_blur=True, grain=True,
                stock=film_grain.FilmGrain.STOCKS[0], seed=0, include_audio=True, filename_prefix="video/finished",
                format=next(iter(write.FORMATS)), review_copy=True, reference=None, profile=None,
                embed_workflow=True):
        if reference is not None and profile is not None:
            raise ValueError("Finish Video: connect either reference or profile. Disconnect one to choose the look.")
        if min(start_frame, frame_count, chunk_size) < 0 or chunk_size > 256:
            raise ValueError("Finish Video: use a nonnegative range and a chunk_size from 0 to 256.")
        if error := write.prefix_error(filename_prefix):
            raise ValueError("Finish Video: " + error)
        if profile is not None:
            validate(profile)
        node_id = getattr(cls.hidden, "unique_id", None)

        def status(text):
            if node_id is not None:
                from server import PromptServer
                send = getattr(PromptServer.instance, "send_progress_text", None)
                if send is not None:
                    send(text, node_id)

        status("Counting render frames.")
        clip = _Clip.scan(video, working_resolution, start_frame, frame_count)
        n, h, w = clip.shape[:3]
        step = min(n, _chunk_size(w, h, chunk_size))
        span = f"frame {start_frame}" if n == 1 else f"frames {start_frame} to {start_frame + n - 1}"
        chunks = "1 chunk" if n == step else f"{math.ceil(n / step)} chunks, up to {_frame_count(step)} each"
        lines = [f"Source {span} ({n} at {w} x {h}).", f"{chunks}. Output mix {strength:.0%}."]
        if frame_count > n:
            lines.insert(0, f"WARNING: Requested {frame_count} frames. Only {_frame_count(n)} available.")
        if clip.timing.warning:
            lines.insert(0, clip.timing.warning)
        if reference is not None and strength and any((tone, color, optics, grain)):
            status("Measuring the reference.")
            film = _Clip.scan(reference, working_resolution, reference=True)
            with film.samples() as samples:
                profile = profiles._measure_reference(samples, "auto" if grain else "off", tone=tone, color=color,
                                                      lens=optics, render_edge=max(h, w))
            film.check_file()
            lines.append(f"Measured the reference across {_frame_count(len(film))}.")
        elif profile is not None:
            lines.append(f"Using a film profile from {_frame_count(profile['frames'])}.")
        status("Fitting the render.")
        clip, add_grain = _fit(clip, profile, strength, tone, color, optics, motion_blur, grain, stock, seed, lines)

        def sound():
            timing = clip.timing
            if include_audio and timing.audio:
                yield from proxy._audio_parts(clip.path, timing.origin, timing.start, timing.stop)

        status(f"Writing {_frame_count(n)}.")
        path, review, sub = _export(clip, step, strength, add_grain, sound(), filename_prefix, format, review_copy,
                                    cls.hidden, embed_workflow, status)
        lines.append(f"Saved {path}." + (f" Review copy {review}." if review else ""))
        report = "\n".join(lines)
        result = {"text": (report,)}
        if review or format == write.REVIEW:
            result.update(ui.PreviewVideo([ui.SavedResult(review or os.path.basename(path), sub,
                                                          io.FolderType.output)]).as_dict())
        return io.NodeOutput(path, report, ui=result)


NODES = [FinishVideo]
