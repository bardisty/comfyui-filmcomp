"""Write Video: a finishing writer for shots that go back into film.

ComfyUI's own video save truncates to 8 bit before the YUV conversion (untouched pixels come back about one code value
darker), writes 4:2:0, and tags the transfer as sRGB with the frame rate rounded to 2997/125. This writer converts
16-bit RGB with an explicit BT.709 matrix and accurate rounding, tags BT.709 everywhere, keeps the exact rate
(24000/1001), and writes a sidecar JSON next to the video with the prompt that made it (seeds and all settings), so
every take can be traced and re-made. The videos and the sidecar also carry the workflow, so dropping any of them on
ComfyUI's canvas opens it again. Like ComfyUI's own savers, it leaves all of that out when ComfyUI runs with
--disable-metadata. Its H.264 (and Preview Video's) uses x264's grain tuning, which keeps film grain
instead of smoothing it away: on Film Grain's output at crf 10 it kept 89% of the finest grain instead of 67%, for
about 40% more bitrate.
"""

from contextlib import ExitStack, contextmanager
import fractions
import json
import logging
import os
import re
from time import sleep

import av
import av.filter
import numpy as np
import torch

import folder_paths
from comfy.cli_args import args
from comfy_api.latest import io, ui
from .ops import _Progress, _frames, _mask_resize
from .camera import CameraTrack, _frame_list
from .proxy import Source, WorkingResolution, _check_coverage, _delivery

CATEGORY = "FilmComp/Write"
REVIEW = "H.264 4:2:0 8-bit, crf 10 (.mp4, review)"
# The labels are stored in saved workflows, so they stay as they are. Each format: extension, encoder, pixel format,
# encoder options, container options, and the audio encoder with its sample format and settings.
FORMATS = {
    "ProRes 422 HQ, 10-bit (.mov, master)": {
        "ext": "mov", "codec": "prores_ks", "pix": "yuv422p10le", "options": {"profile": "3", "vendor": "apl0"},
        "audio": ("pcm_s16le", "s16", {})},
    # tune=grain keeps the film's grain
    REVIEW: {
        "ext": "mp4", "codec": "libx264", "pix": "yuv420p",
        "options": {"crf": "10", "preset": "slow", "tune": "grain"}, "container": {"movflags": "+faststart"},
        "audio": ("aac", "fltp", {"bit_rate": 320000})},
    "FFV1 10-bit, lossless (.mkv, archive)": {
        "ext": "mkv", "codec": "ffv1", "pix": "yuv444p10le", "options": {"level": "3"},
        "audio": ("flac", "s16", {})},
    # An element for a colorist or compositor: the matte as straight alpha, full range. Without a matte it is opaque
    # 4:4:4 with no alpha plane.
    "ProRes 4444, 10-bit + alpha (.mov, element)": {
        "ext": "mov", "codec": "prores_ks", "pix": "yuv444p10le", "alpha": "yuva444p10le",
        "options": {"profile": "4", "vendor": "apl0"}, "audio": ("pcm_s16le", "s16", {})},
}
PREVIEW = {"codec": "libx264", "pix": "yuv420p", "options": {"preset": "veryfast", "crf": "20", "tune": "grain"},
           "container": {"movflags": "+faststart"}}
SCALE = "out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+bitexact"
TAGS = "colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
# Set on every encoder, as the ffmpeg program set them: the BT.709 tags, progressive, and automatic threads
ENCODER = {"color_primaries": "bt709", "color_trc": "bt709", "colorspace": "bt709", "color_range": "tv",
           "field_order": "progressive", "threads": "auto"}


WINDOWS = os.name == "nt"
PREFIX_TIP = ("Path under ComfyUI's output folder; a counter and the extension are added. For a dated folder, use "
              "%date:yyyy-MM-dd%/shot or %year%-%month%-%day%/shot.")


def prefix_error(prefix):
    """Why Windows can't use this filename_prefix, or None. A colon after the drive letter doesn't fail there: it stores
    the video in a hidden stream of an empty file, and the save counter never sees it, so the next run overwrites it."""
    if not WINDOWS or not isinstance(prefix, str):   # a linked prefix isn't known until the node runs
        return None
    bad = sorted(set(re.findall(r'[<>:"|?*]', re.sub(r"^[A-Za-z]:(?=[\\/])", "", prefix))))
    if not bad:
        return None
    return ("filename_prefix contains %s, which Windows doesn't allow in file names. ComfyUI's page fills in "
            "%%date:yyyy-MM-dd%% when you press Run. In an API prompt, use %%year%%-%%month%%-%%day%%." % " ".join(bad))


def frame_rate(fps):
    """23.976... -> '24000/1001', 24.0 -> '24/1', 29.97 -> '30000/1001'."""
    for num in (24000, 30000, 60000):
        if abs(fps - num / 1001) < 1e-3:
            return "%d/1001" % num
    f = fractions.Fraction(float(fps)).limit_denominator(1001)
    return "%d/%d" % (f.numerator, f.denominator)


def _layout(channels, name=None):
    # ComfyUI AUDIO from other nodes may only carry a waveform. FFmpeg's "Nc"
    # spelling selects its default layout for N channels when labels are missing.
    if not name or name == f"{channels} channels":
        name = f"{channels}c"
    try:
        layout = av.AudioLayout(name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported audio layout {name!r} for {channels} channels.") from exc
    if len(layout.channels) != channels:
        raise ValueError(f"Audio layout {name!r} does not match the {channels}-channel waveform.")
    return layout.name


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


@contextmanager
def _complete_or_removed(*paths):
    """Cancel or an error leaves no half-written file behind. Files that were already there stay."""
    ours = [path for path in paths if path and not os.path.exists(path)]
    try:
        yield
    except BaseException:
        for path in ours:
            try:
                _retry_locked(os.remove, path)
            except FileNotFoundError:
                pass
            except OSError as exc:    # keep the first error
                logging.warning("FilmComp: could not remove the unfinished file %s: %s", path, exc)
        raise


@contextmanager
def _writing(node, path):
    # Attribute failures to the operation that raised them. While both encoders
    # are open, a failure in the master also unwinds the review context.
    try:
        yield
    except av.FFmpegError as e:
        raise RuntimeError("%s: couldn't write %s: %s" % (node, os.path.basename(path), e)) from e


@contextmanager
def _encoder(node, path, w, h, rate, spec, src, scale, sound, tags=None):
    """One open file for the whole shot. The master and review each have their own filter and timestamps."""
    tb = 1 / rate
    pix = spec["alpha"] if src == "rgba64le" else spec["pix"]
    container = dict(spec.get("container", {}))
    if tags and spec["ext"] in ("mov", "mp4"):   # these drop names they don't know unless asked to keep them
        container["movflags"] = container.get("movflags", "") + "+use_metadata_tags"
    with ExitStack() as stack:
        with _writing(node, path):
            out = stack.enter_context(av.open(path, "w", container_options=container))
            out.metadata.update(tags or {})
            v = out.add_stream(spec["codec"], rate=rate, options={**spec["options"], **ENCODER})
            vc = v.codec_context
            vc.width, vc.height, vc.pix_fmt = w, h, pix
            # Frame and slice threads, as in ffmpeg. PyAV's default slice threads compress x264 worse.
            vc.thread_type = "AUTO"
            if sound is not None:
                sr, layout = sound
                codec, fmt, settings = spec["audio"]
                a = out.add_stream(codec, rate=sr)
                a.codec_context.layout, a.codec_context.format = layout, fmt
                for k, val in settings.items():
                    setattr(a.codec_context, k, val)
            graph = av.filter.Graph()
            graph.link_nodes(graph.add_buffer(width=w, height=h, format=src, time_base=tb), graph.add("scale", scale),
                             graph.add("format", pix), graph.add("setparams", TAGS),
                             graph.add("buffersink")).configure()

        @_writing(node, path)
        def video(arr, n):
            f = av.VideoFrame.from_ndarray(arr, format=src)
            f.pts, f.time_base = n, tb
            graph.vpush(f)
            out.mux(v.encode(graph.vpull()))

        @_writing(node, path)
        def audio(pcm, sent):
            f = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)
            f.sample_rate, f.pts, f.time_base = sr, sent, fractions.Fraction(1, sr)
            out.mux(a.encode(f))

        yield video, audio
        with _writing(node, path):
            out.mux(v.encode(None))
            if sound is not None:
                out.mux(a.encode(None))
            stack.close()


def _encode(node, path, chunks, w, h, rate, spec, src="rgb48le", scale=SCALE, audio=None, *,
            audio_parts=None, review=None, tags=None, progress=None):
    """Interleave audio and video on one timeline. Both encoders consume the same frames in one pass. The review copy has
    no alpha, so it takes only the color of an rgba64le master's frames."""
    rate = fractions.Fraction(rate)
    if audio is not None:
        audio_parts = [(int(audio["sample_rate"]), audio["waveform"][0].float().cpu().numpy(),
                        audio.get("channel_layout"))]
    parts = iter(audio_parts) if audio_parts is not None else iter(())
    part = next(parts, None)
    sound = (part[0], _layout(part[1].shape[0], part[2])) if part is not None else None
    with ExitStack() as stack:
        outputs = [stack.enter_context(_encoder(node, path, w, h, rate, spec, src, scale, sound, tags))]
        if review:
            outputs.append(stack.enter_context(_encoder(node, review, w, h, rate, FORMATS[REVIEW],
                                                        "rgb48le" if src == "rgba64le" else src, scale, sound, tags)))
        sent = pos = 0

        def send_audio(upto=None):
            nonlocal part, sent, pos
            while part is not None and (upto is None or sent < upto):
                wav = part[1]
                end = wav.shape[1] if upto is None else min(wav.shape[1], pos + upto - sent)
                if end > pos:
                    pcm = (wav[:, pos:end].T.clip(-1, 1) * 32767).round().astype("<i2")
                    for _, send in outputs:
                        send(pcm, sent)
                    sent += end - pos
                pos = end
                if pos == wav.shape[1]:
                    part = next(parts, None)
                    pos = 0

        n = 0
        for chunk in chunks:
            if src == "rgba64le":
                # Map full-range alpha onto the nearest 10-bit code before the scale filter divides by 64.
                chunk[..., 3] = (chunk[..., 3].astype("<u4") * 1023 + 32767) // 65535 << 6
            for arr in chunk:
                for i, (send, _) in enumerate(outputs):
                    send(np.ascontiguousarray(arr[..., :3]) if i and src == "rgba64le" else arr, n)
                n += 1
                if part is not None:
                    send_audio(round(n * sound[0] / rate))
                if progress is not None:
                    progress.update()
        send_audio()  # Keep the audio tail on untrimmed shots.


def _write(path, images, rate, fmt, audio=None, matte=None, tags=None, review=None):
    """With a matte (one per frame, any size), writes it as the format's alpha. review is the path of an H.264 copy."""
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    if w % 2 or h % 2:
        raise ValueError("Write Video: the frames are %dx%d, and video needs an even width and height. Crop or resize "
                         "them by a pixel first (for example with Image Crop or Upscale Image)." % (w, h))

    def chunks():
        for s in range(0, n, 8):
            x = images[s:s + 8, ..., :3]
            if matte is not None:
                x = torch.cat([x, _mask_resize(matte[s:s + 8].float(), h, w)[..., None].to(x)], dim=-1)
            yield (x.clamp(0, 1) * 65535).round().to(torch.int32).cpu().numpy().astype("<u2")

    _encode("Write Video", path, chunks(), w, h, rate, FORMATS[fmt], "rgb48le" if matte is None else "rgba64le",
            audio=audio, review=review, tags=tags, progress=_Progress(n))


EMBED_TIP = ("Store the workflow in the video, as Save Video does. Drop the file on ComfyUI's canvas to open it again. "
             "Turn this off for a file you send to someone else, because the workflow includes your prompts. The JSON file "
             "next to the video still has it.")


def workflow_of(hidden):
    return (getattr(hidden, "extra_pnginfo", None) or {}).get("workflow")


def workflow_tags(hidden):
    """The workflow and the prompt, under the names ComfyUI looks for in a dropped file. Empty with --disable-metadata,
    as for ComfyUI's own savers."""
    if args.disable_metadata:
        return {}
    tags = dict(getattr(hidden, "extra_pnginfo", None) or {})
    if getattr(hidden, "prompt", None) is not None:
        tags["prompt"] = hidden.prompt
    return {name: json.dumps(value) for name, value in tags.items()}


def sidecar(path, review, frames, w, h, rate, fmt, prompt, alpha=None, workflow=None):
    """The sidecar JSON's contents. The prompt and the workflow hold every widget value, so they are left out when
    ComfyUI runs with --disable-metadata, as ComfyUI's own savers do. The workflow's own keys sit beside these, so
    ComfyUI opens the sidecar as a workflow file. alpha says how the file's alpha is stored, when it has one."""
    side = {"file": os.path.basename(path), "review": os.path.basename(review) if review else None,
            "frames": frames, "size": [w, h], "fps": rate, "format": fmt,
            "color": "BT.709 matrix/primaries/transfer, limited range"}
    if alpha:
        side["alpha"] = alpha
    if not args.disable_metadata:
        side["prompt"] = prompt
        side.update({key: value for key, value in (workflow or {}).items() if key not in side})
    return side


def _scaled_down(source):
    """Whether the export goes back to a film larger than the frames that were worked on."""
    return source is not None and source.native and source.working != source.size


def _coverage_note(source, coverage, tracked, chunks):
    """A line for the report when part of the edit isn't in the file, or when the same wiring would stop a larger clip."""
    if chunks is not None:
        lost = {t: share for t, share in sorted(chunks.lost.items()) if share > 0}
        if not lost:
            return ""
        most = max(lost.values())
        share = "all" if most > 0.995 else "up to %.0f%%" % (100 * most) if most >= 0.01 else "under 1%"
        return ("\nWARNING: %s of the edit is missing from the file in %d of %d frames (%s), because it lies outside "
                "coverage. The original film is kept there. Grow coverage until it holds everything the workflow "
                "changed. A grade over the whole frame is undone there too."
                % (share, len(lost), len(chunks.lost), _frame_list(lost)))
    if source is None or not source.native:
        return ""
    try:
        _check_coverage(source, coverage, tracked)
    except ValueError:
        return ("\nThis clip exported at its own size, so it needed no coverage. A larger one stops here until coverage "
                "%s." % ("is connected" if coverage is None else "matches the size of the frames"))
    return ""


def _has_sound(path):
    try:
        with av.open(path) as c:
            return bool(c.streams.audio)
    except (OSError, av.FFmpegError):
        return False


def _sound_note(audio, source, frames, rate):
    """A line for the report when the sound outlasts the picture, or when the film's sound was left behind."""
    if audio is None:
        if source is not None and _has_sound(source.path):
            return ("\nThe film has sound, but none reached this node, so the file is silent. To keep it, connect audio "
                    "from Working Resolution.")
        return ""
    sound, picture = audio["waveform"].shape[-1] / audio["sample_rate"], frames / rate
    if sound - picture <= max(2 / rate, 0.1):   # a clip's own sound can end a frame or two after its picture
        return ""
    return ("\nWARNING: the sound lasts %.2f s and the picture %.2f s, so the sound runs on after the last frame. Check "
            "for a step that shortened the shot, such as a model that returned fewer frames." % (sound, picture))


class WriteVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompWriteVideo",
            display_name="FilmComp: Write Video",
            search_aliases=["filmcomp", "save video", "export", "prores", "write video", "ffv1", "master"],
            category=CATEGORY,
            description="Writes a finished shot for going back into the film: 16-bit in, explicit BT.709 conversion "
                        "with accurate rounding, BT.709 tags, the exact frame rate (24000/1001 for 23.976), and the "
                        "original footage's audio. A sidecar JSON next to it records the prompt that made it (seeds and all "
                        "settings), unless ComfyUI runs with --disable-metadata. Optionally a review copy (H.264) that plays in the browser. "
                        "ProRes 4444 writes the matte as straight alpha, for grading or compositing the element.",
            inputs=[
                io.Image.Input("images", lazy=True, tooltip="The finished frames, at full precision."),
                io.Float.Input("fps", default=23.976, min=1.0, max=240.0, step=0.001, force_input=True,
                               tooltip="From Working Resolution or Get Video Components. If no node gives you the rate, "
                                       "add a Float node and type it. 23.976 is written as exactly 24000/1001."),
                io.String.Input("filename_prefix", default="video/shot", tooltip=PREFIX_TIP),
                io.Combo.Input("format", options=list(FORMATS), default=list(FORMATS)[0],
                               tooltip="ProRes for a master to cut back into the film, H.264 to review (tuned "
                                       "to keep film grain), FFV1 to archive losslessly, ProRes 4444 for an element "
                                       "with the matte as its alpha."),
                io.Boolean.Input("review_copy", default=True,
                                 tooltip="Also write an H.264 copy (same tags) that previews in the browser."),
                io.Audio.Input("audio", optional=True, tooltip="For a frame range, use audio from the same Working "
                               "Resolution node as the images. All supplied audio samples are written, and the "
                               "report warns when they outlast the picture."),
                Source.Input("source", optional=True, tooltip="From Working Resolution. Writes at the source file's size: the "
                             "finished area goes over the original frames, read one at a time. Needs coverage."),
                CameraTrack.Input("track", optional=True, lazy=True, tooltip="The camera track, when coverage is on its "
                                  "stabilized canvas. Leave it open when coverage lies on the frames themselves."),
                io.Mask.Input("coverage", optional=True, tooltip="Everything the workflow changed, for writing "
                              "at the source's size. The original film is kept outside it. On the stabilized canvas "
                              "when track is connected, otherwise on the frames."),
                io.Mask.Input("ground_mask", optional=True, lazy=True, tooltip="Optional stabilized ground replacement area."),
                io.Boolean.Input("replace_ground", optional=True, force_input=True, default=False,
                                 tooltip="Also write the area in ground_mask from the finished frames."),
                io.Boolean.Input("monochrome", optional=True, force_input=True, default=False,
                                 tooltip="Convert the source background to monochrome too."),
                io.Mask.Input("matte", optional=True, lazy=True,
                              tooltip="The element's matte, matching the images (Restore Camera Move's mask). Written "
                                      "as straight alpha by ProRes 4444; other formats have no alpha. The color at "
                                      "the element's soft edge is the finished composite, so it carries the plate "
                                      "behind the element. At source resolution, keep the matte inside the coverage: "
                                      "alpha is zero beyond it."),
                io.Boolean.Input("embed_workflow", default=True, optional=True, tooltip=EMBED_TIP),
            ],
            outputs=[io.String.Output(display_name="path", tooltip="The written file, relative to the output folder.")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def validate_inputs(cls, filename_prefix=None):
        return prefix_error(filename_prefix) or True

    @classmethod
    def check_lazy_status(cls, source=None, coverage=None, replace_ground=False, **kwargs):
        # These inputs are lazy so that a missing coverage stops the run here, before the slow nodes in front of them.
        # ComfyUI passes None for a connected input that hasn't run, and leaves out one that isn't connected.
        wanted = ["images", "track", "matte"]
        if _scaled_down(source):
            _check_coverage(source, coverage, "track" in kwargs)
            if replace_ground:
                wanted.append("ground_mask")
        return [name for name in wanted if name in kwargs and kwargs[name] is None]

    @classmethod
    def execute(cls, images, fps, filename_prefix, format, review_copy, audio=None, source=None,
                track=None, coverage=None, ground_mask=None, replace_ground=False, monochrome=False,
                matte=None, embed_workflow=True) -> io.NodeOutput:
        out_dir = folder_paths.get_output_directory()
        h, w = images.shape[1], images.shape[2]
        alpha = matte is not None and "alpha" in FORMATS[format]
        unused = matte is not None and not alpha
        matte = _frames(matte, images.shape[0], "Write Video", "matte") if alpha else None
        chunks = None
        if _scaled_down(source):
            w, h = source.size
            chunks = _delivery(source, images, track, coverage, ground_mask, replace_ground, monochrome, matte)

        tags = workflow_tags(cls.hidden) if embed_workflow else None
        if error := prefix_error(filename_prefix):
            raise ValueError("Write Video: " + error)
        full, name, counter, sub, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
        rate = frame_rate(fps)
        ext = FORMATS[format]["ext"]
        base = "%s_%05d_" % (name, counter)
        path = os.path.join(full, base + "." + ext)
        review = os.path.join(full, base + "review.mp4") if review_copy and ext != "mp4" else None
        with _complete_or_removed(path, review):
            if chunks is None:
                _write(path, images, rate, format, audio, matte, tags, review)
            else:
                _encode("Write Video", path, chunks(alpha), w, h, rate, FORMATS[format],
                        "rgba64le" if alpha else "rgb48le", audio=audio, review=review, tags=tags,
                        progress=_Progress(images.shape[0]))
        results = []
        if review:
            results.append(ui.SavedResult(os.path.basename(review), sub, io.FolderType.output))
        elif ext == "mp4":
            results.append(ui.SavedResult(os.path.basename(path), sub, io.FolderType.output))
        side = sidecar(path, review, int(images.shape[0]), w, h, rate, format, cls.hidden.prompt,
                       "straight" if alpha else None, workflow=workflow_of(cls.hidden))
        with open(os.path.join(full, base + ".json"), "w", encoding="utf-8") as f:
            json.dump(side, f, indent=1, ensure_ascii=False, default=str)
        rel = os.path.relpath(path, out_dir)
        wrote = "wrote %s (output folder)%s%s, and its settings in %s" % (
            rel, " with the matte as straight alpha" if alpha else "",
            (", review copy " + os.path.basename(review)) if review else "", base + ".json")
        n, exact = int(images.shape[0]), fractions.Fraction(rate)
        wrote += "\n%dx%d, %d %s at %g fps, %.2f s." % (w, h, n, "frame" if n == 1 else "frames",
                                                       round(float(exact), 3), n / exact)
        wrote += _coverage_note(source, coverage, track is not None, chunks)
        cut = [v for v in getattr(chunks, "cut", {}).values() if v > 0]
        if cut:
            share = "up to %.0f%%" % (100 * max(cut)) if max(cut) >= 0.01 else "under 1%"
            wrote += ("\nWARNING: the matte reaches past the coverage in %d of %d frames, and %s of it is cut "
                      "from the alpha. At source resolution alpha is zero beyond the coverage, and the edge there shows "
                      "the plate. Keep the matte inside the coverage: use a smaller matte or a larger coverage. With a "
                      "moving camera, set Stabilize's canvas to add margins so every frame fits."
                      % (len(cut), images.shape[0], share))
        if unused:
            wrote += ("\nWARNING: the matte is connected, but %s has no alpha, so it isn't written. Choose "
                      "ProRes 4444 to deliver the element with its matte." % format.split(",")[0])
        wrote += _sound_note(audio, source, images.shape[0], fractions.Fraction(rate))
        if not results:
            return io.NodeOutput(rel, ui=ui.PreviewText(wrote))
        return io.NodeOutput(rel, ui={**ui.PreviewVideo(results).as_dict(), "text": (wrote,)})


class PreviewVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompPreviewVideo",
            display_name="FilmComp: Preview Video",
            search_aliases=["filmcomp", "preview video", "play video", "show mask"],
            category=CATEGORY,
            description="Plays frames in the node, for checking a step in the middle of a workflow. A mask, if "
                        "connected, is tinted yellow over the frames. The preview is a quick H.264 in ComfyUI's temp "
                        "folder; nothing is written to the output folder. It keeps only part of the finest film "
                        "grain, so judge grain on Write Video's output.",
            inputs=[
                io.Image.Input("images", lazy=True, tooltip="The frames to play."),
                io.Mask.Input("mask", optional=True, lazy=True, tooltip="Shown as a yellow tint over the frames."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, tooltip="Playback speed."),
                io.Int.Input("max_width", default=960, min=64, max=4096,
                             tooltip="Wider frames are scaled down for the preview."),
                io.Boolean.Input("enabled", optional=True, force_input=True, default=True,
                                 tooltip="When off, skip this preview and its image and mask branches."),
            ],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def check_lazy_status(cls, enabled=True, **kwargs):
        if not enabled:
            return []
        return [key for key in ("images", "mask") if key in kwargs and kwargs[key] is None]

    @classmethod
    def execute(cls, images, fps, max_width, mask=None, enabled=True) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(ui=ui.PreviewVideo([]))
        import torch.nn.functional as F
        n, h, w = images.shape[0], images.shape[1], images.shape[2]
        mask = _frames(mask, n, "Preview Video", "mask")
        k = min(1.0, max_width / w)
        w2, h2 = max(2, int(round(w * k / 2)) * 2), max(2, int(round(h * k / 2)) * 2)
        full, name, counter, sub, _ = folder_paths.get_save_image_path("filmcomp_preview",
                                                                       folder_paths.get_temp_directory(), w2, h2)
        fname = "%s_%05d_.mp4" % (name, counter)
        yellow = torch.tensor([1.0, 212 / 255, 0.0]).view(1, 1, 1, 3)

        def chunks():
            for s in range(0, n, 16):
                x = images[s:s + 16, ..., :3].float().cpu()
                if (h2, w2) != (h, w):
                    x = F.interpolate(x.movedim(-1, 1), size=(h2, w2), mode="area").movedim(1, -1)
                if mask is not None:
                    idx = torch.arange(s, s + x.shape[0]).clamp(max=mask.shape[0] - 1)
                    m = F.interpolate(mask[idx].float().cpu()[:, None], size=(h2, w2), mode="bilinear",
                                      align_corners=False)[:, 0, ..., None].clamp(0, 1) * 0.5
                    x = x * (1 - m) + yellow * m
                yield (x.clamp(0, 1) * 255).round().to(torch.uint8).numpy()

        path = os.path.join(full, fname)
        with _complete_or_removed(path):
            _encode("Preview Video", path, chunks(), w2, h2, frame_rate(fps), PREVIEW, src="rgb24",
                    scale="out_color_matrix=bt709:out_range=tv", progress=_Progress(n))
        return io.NodeOutput(ui=ui.PreviewVideo([ui.SavedResult(fname, sub, io.FolderType.temp)]))


NODES = [WorkingResolution, WriteVideo, PreviewVideo]
