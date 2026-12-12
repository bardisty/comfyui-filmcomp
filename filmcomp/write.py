"""Write Video: a finishing writer for shots that go back into film.

ComfyUI's own video save truncates to 8 bit before the YUV conversion (untouched pixels come back about one code value
darker), writes 4:2:0, and tags the transfer as sRGB with the frame rate rounded to 2997/125. This writer converts
16-bit RGB with an explicit BT.709 matrix and accurate rounding, tags BT.709 everywhere, keeps the exact rate
(24000/1001), and writes a sidecar JSON next to the video with the prompt that made it (seeds and all settings), so
every take can be traced and re-made. Like ComfyUI's own savers, it leaves the prompt out when ComfyUI runs with
--disable-metadata. Its H.264 (and Preview Video's) uses x264's grain tuning, which keeps film grain
instead of smoothing it away: on Film Grain's output at crf 10 it kept 89% of the finest grain instead of 67%, for
about 40% more bitrate.
"""

import fractions
import json
import os
import shutil
import subprocess
import tempfile
import wave

import torch

import folder_paths
from comfy.cli_args import args
from comfy_api.latest import io, ui
from .ops import _frames

CATEGORY = "FilmComp/Write"
FORMATS = {
    "ProRes 422 HQ, 10-bit (.mov, master)": ("mov", ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
                                                     "-pix_fmt", "yuv422p10le"], "yuv422p10le",
                                             ["-c:a", "pcm_s16le"]),
    # the label is stored in saved workflows, so it stays as it is; -tune grain keeps the film's grain
    "H.264 4:2:0 8-bit, crf 10 (.mp4, review)": ("mp4", ["-c:v", "libx264", "-crf", "10", "-preset", "slow",
                                                        "-tune", "grain", "-pix_fmt", "yuv420p",
                                                        "-movflags", "+faststart"], "yuv420p",
                                                ["-c:a", "aac", "-b:a", "320k"]),
    "FFV1 10-bit, lossless (.mkv, archive)": ("mkv", ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p10le"],
                                              "yuv444p10le", ["-c:a", "flac"]),
}
ACC = "accurate_rnd+full_chroma_int+bitexact"
TAGS = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"


def _ffmpeg(node):
    """Path of ffmpeg, or an error that says how to get it."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("%s needs ffmpeg, which isn't on PATH. Install it (on Windows: winget install ffmpeg), "
                           "then restart ComfyUI." % node)
    return path


def _finish(proc, node, write_frames):
    """Feed ffmpeg and wait for it. If ffmpeg stops early (an encoder missing from its build, a bad path), writing
    fails with a broken pipe before its own message is read, so read that message and raise it instead."""
    try:
        write_frames()
        proc.stdin.close()
    except OSError:
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError("%s: ffmpeg failed: %s" % (node, err[-2000:].strip() or "no message"))


def frame_rate(fps):
    """23.976... -> '24000/1001', 24.0 -> '24/1', 29.97 -> '30000/1001'."""
    for num in (24000, 30000, 60000):
        if abs(fps - num / 1001) < 1e-3:
            return "%d/1001" % num
    f = fractions.Fraction(float(fps)).limit_denominator(1001)
    return "%d/%d" % (f.numerator, f.denominator)


def _write(path, images, rate, fmt, audio=None):
    ext, vargs, pix, aargs = FORMATS[fmt]
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    if w % 2 or h % 2:
        raise ValueError("Write Video: the frames are %dx%d, and video needs an even width and height. Crop or resize "
                         "them by a pixel first (for example with Image Crop or Upscale Image)." % (w, h))
    cmd = [_ffmpeg("Write Video"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "%dx%d" % (w, h),
           "-framerate", rate, "-i", "-"]
    tmp = None
    if audio is not None:
        wav = audio["waveform"][0].float().clamp(-1, 1).cpu().numpy()        # [C, S]
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(wav.shape[0])
            wf.setsampwidth(2)
            wf.setframerate(int(audio["sample_rate"]))
            wf.writeframes((wav.T * 32767).round().astype("<i2").tobytes())
        cmd += ["-i", tmp.name]
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=%s,format=%s,%s" % (ACC, pix, TAGS),
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            *vargs, "-r", rate, "-map", "0:v"]
    if tmp is not None:
        # no -shortest: a plate's audio can end slightly before its video, and every frame must be kept
        cmd += ["-map", "1:a", *aargs]
    cmd.append(path)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    def frames():
        for s in range(0, n, 8):
            chunk = (images[s:s + 8, ..., :3].clamp(0, 1) * 65535).round().to(torch.int32).cpu().numpy()
            proc.stdin.write(chunk.astype("<u2").tobytes())

    try:
        _finish(proc, "Write Video", frames)
    finally:
        if tmp is not None:
            os.unlink(tmp.name)


def sidecar(path, review, frames, w, h, rate, fmt, prompt):
    """The sidecar JSON's contents. The prompt holds every widget value in the workflow, so it is left out when ComfyUI
    runs with --disable-metadata, as ComfyUI's own savers do."""
    side = {"file": os.path.basename(path), "review": os.path.basename(review) if review else None,
            "frames": frames, "size": [w, h], "fps": rate, "format": fmt,
            "color": "BT.709 matrix/primaries/transfer, limited range"}
    if not args.disable_metadata:
        side["prompt"] = prompt
    return side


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
                        "settings), unless ComfyUI runs with --disable-metadata. Optionally a review copy (H.264) that plays in the browser.",
            inputs=[
                io.Image.Input("images", tooltip="The finished frames, at full precision."),
                io.Float.Input("fps", default=23.976, min=1.0, max=240.0, step=0.001, force_input=True,
                               tooltip="From Get Video Components; 23.976 is written as exactly 24000/1001."),
                io.String.Input("filename_prefix", default="video/shot",
                                tooltip="Path under ComfyUI's output folder; a counter and the extension are added."),
                io.Combo.Input("format", options=list(FORMATS), default=list(FORMATS)[0],
                               tooltip="ProRes for a master to cut back into the film, H.264 to review (tuned "
                                       "to keep film grain), FFV1 to archive losslessly."),
                io.Boolean.Input("review_copy", default=True,
                                 tooltip="Also write an H.264 copy (same tags) that previews in the browser."),
                io.Audio.Input("audio", optional=True, tooltip="The original footage's audio, from Get Video Components."),
            ],
            outputs=[io.String.Output(display_name="path", tooltip="The written file, relative to the output folder.")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, fps, filename_prefix, format, review_copy, audio=None) -> io.NodeOutput:
        out_dir = folder_paths.get_output_directory()
        h, w = images.shape[1], images.shape[2]
        full, name, counter, sub, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
        rate = frame_rate(fps)
        ext = FORMATS[format][0]
        base = "%s_%05d_" % (name, counter)
        path = os.path.join(full, base + "." + ext)
        _write(path, images, rate, format, audio)
        results = []
        review = None
        if review_copy and ext != "mp4":
            review = os.path.join(full, base + "review.mp4")
            _write(review, images, rate, list(FORMATS)[1], audio)
            results.append(ui.SavedResult(os.path.basename(review), sub, io.FolderType.output))
        elif ext == "mp4":
            results.append(ui.SavedResult(os.path.basename(path), sub, io.FolderType.output))
        side = sidecar(path, review, int(images.shape[0]), w, h, rate, format, cls.hidden.prompt)
        with open(os.path.join(full, base + ".json"), "w", encoding="utf-8") as f:
            json.dump(side, f, indent=1, ensure_ascii=False, default=str)
        rel = os.path.relpath(path, out_dir)
        wrote = "wrote %s (output folder)%s, and its settings in %s" % (
            rel, (", review copy " + os.path.basename(review)) if review else "", base + ".json")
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
                io.Image.Input("images", tooltip="The frames to play."),
                io.Mask.Input("mask", optional=True, tooltip="Shown as a yellow tint over the frames."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, tooltip="Playback speed."),
                io.Int.Input("max_width", default=960, min=64, max=4096,
                             tooltip="Wider frames are scaled down for the preview."),
            ],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, fps, max_width, mask=None) -> io.NodeOutput:
        import torch.nn.functional as F
        n, h, w = images.shape[0], images.shape[1], images.shape[2]
        mask = _frames(mask, n, "Preview Video", "mask")
        k = min(1.0, max_width / w)
        w2, h2 = max(2, int(round(w * k / 2)) * 2), max(2, int(round(h * k / 2)) * 2)
        full, name, counter, sub, _ = folder_paths.get_save_image_path("filmcomp_preview",
                                                                       folder_paths.get_temp_directory(), w2, h2)
        fname = "%s_%05d_.mp4" % (name, counter)
        cmd = [_ffmpeg("Preview Video"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w2, h2),
               "-framerate", frame_rate(fps), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-tune", "grain",
               "-color_primaries", "bt709", "-color_trc", "bt709",
               "-colorspace", "bt709", "-movflags", "+faststart", os.path.join(full, fname)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        yellow = torch.tensor([1.0, 212 / 255, 0.0]).view(1, 1, 1, 3)
        def frames():
            for s in range(0, n, 16):
                x = images[s:s + 16, ..., :3].float().cpu()
                if (h2, w2) != (h, w):
                    x = F.interpolate(x.movedim(-1, 1), size=(h2, w2), mode="area").movedim(1, -1)
                if mask is not None:
                    idx = torch.arange(s, s + x.shape[0]).clamp(max=mask.shape[0] - 1)
                    m = F.interpolate(mask[idx].float().cpu()[:, None], size=(h2, w2), mode="bilinear",
                                      align_corners=False)[:, 0, ..., None].clamp(0, 1) * 0.5
                    x = x * (1 - m) + yellow * m
                proc.stdin.write((x.clamp(0, 1) * 255).round().to(torch.uint8).numpy().tobytes())

        try:
            _finish(proc, "Preview Video", frames)
        finally:
            if proc.poll() is None:
                proc.kill()
        return io.NodeOutput(ui=ui.PreviewVideo([ui.SavedResult(fname, sub, io.FolderType.temp)]))


NODES = [WriteVideo, PreviewVideo]
