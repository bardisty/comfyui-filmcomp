"""Decode working frames and retain a file reference for streaming source-size delivery."""

from dataclasses import dataclass
import os

import av
import cv2
import numpy as np
import torch

from comfy_api.latest import io, ui
from .camera import _margins, _native_frame, _pixel_scale, _shifted, _warp
from .ops import REPORTING

Source = io.Custom("FILMCOMP_SOURCE")


@dataclass(frozen=True)
class PlateSource:
    path: str
    stamp: tuple
    size: tuple
    working: tuple
    count: int
    native: bool


def _stamp(path):
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


def _size(w, h, edge, prevent):
    if prevent and min(w, h) <= edge:
        return w, h
    scale = edge / min(w, h)
    return tuple(max(2, 2 * round(d * scale / 2)) for d in (w, h))


def _rotation(frame):
    return round(getattr(frame, "rotation", 0) / 90) % 4


def _rgb(frame, size):
    """The frame as 16-bit RGB. Converted through float, as ComfyUI's own loader does: swscale's integer conversion reads
    an 8-bit clip 1 to 2 codes too dark, and PyAV's flag for an accurate one is newer than the PyAV ComfyUI requires."""
    k = _rotation(frame)
    w, h = size[::-1] if k % 2 else size
    if (frame.width, frame.height) == (w, h):
        small = frame.reformat(format="gbrpf32le")
    else:
        small = frame.reformat(width=w, height=h, format="gbrpf32le", interpolation="LANCZOS")
    rgb = np.rint(np.clip(small.to_ndarray(), 0, 1) * 65535).astype("<u2")
    return np.rot90(rgb, k)


def _decode(path, edge, prevent, native):
    stamp = _stamp(path)
    frames, sound = [], []
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("Working Resolution: choose a file with a video stream.")
        video = container.streams.video[0]
        rate = video.average_rate or video.guessed_rate
        if not rate:
            raise ValueError("Working Resolution: the clip has no frame rate.")
        streams = [video]
        if container.streams.audio:
            streams.append(container.streams.audio[0])
        audio_start = video_start = None
        resampler = av.AudioResampler(format="fltp")
        for packet in container.demux(*streams):
            for frame in packet.decode():
                if isinstance(frame, av.AudioFrame):
                    if audio_start is None:
                        audio_start = frame.time
                    sound.extend(f.to_ndarray() for f in resampler.resample(frame))
                    sr = frame.sample_rate
                    continue
                if not frames:
                    video_start = frame.time
                    size = (frame.width, frame.height)
                    if _rotation(frame) % 2:
                        size = size[::-1]
                    working = _size(*size, edge, prevent)
                    if any(d % 2 for d in (size if native else working)):
                        raise ValueError("Working Resolution: delivery requires even dimensions. Crop the clip first.")
                frames.append(_rgb(frame, working))
        if not frames:
            raise ValueError("Working Resolution: no video frames decoded.")
        audio = None
        if sound:
            sound.extend(f.to_ndarray() for f in resampler.resample(None))
            wave = np.concatenate(sound, axis=1)
            if audio_start is not None and video_start is not None:
                offset = round((audio_start - video_start) * sr)
                if offset > 0:
                    wave = np.pad(wave, ((0, 0), (offset, 0)))
                elif offset < 0:
                    wave = wave[:, -offset:]
            if wave.shape[1]:
                audio = {"waveform": torch.from_numpy(wave)[None], "sample_rate": sr}
    # Container frame counts can be missing or wrong. Release packed frames as we fill the float batch.
    count = len(frames)
    images = torch.empty((count, working[1], working[0], 3), dtype=torch.float32, device="cpu")
    for i in reversed(range(count)):
        rgb = frames.pop()
        np.divide(rgb, np.float32(np.iinfo(rgb.dtype).max), out=images[i].numpy())
    return images, audio, float(rate), PlateSource(path, stamp, size, working, count, native)


class WorkingResolution(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompWorkingResolution", display_name="FilmComp: Working Resolution",
            category="FilmComp/Write",
            description="Decode a short, constant-frame-rate file at working size. Connect source to Write Video "
                        "to composite the finished area over the original frames at export.",
            inputs=[
                io.Video.Input("video", tooltip="One untrimmed file from Load Video."),
                io.Combo.Input("working_resolution", options=["360p", "480p", "540p", "720p", "1080p"],
                               default="720p", tooltip="Short edge in pixels. Lower this to reduce memory use."),
                io.Boolean.Input("prevent_upscaling", default=True, tooltip="Keep smaller clips at their original size."),
                io.Boolean.Input("deliver_at_source_resolution", default=True,
                                 tooltip="Write Video rereads the file frame by frame for the master and review."),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio"),
                     io.Float.Output(display_name="fps"), Source.Output(display_name="source")],
            **REPORTING,
        )

    @classmethod
    def execute(cls, video, working_resolution, prevent_upscaling, deliver_at_source_resolution):
        if not hasattr(video, "get_active_trim_window") or video.get_active_trim_window() != (0.0, 0.0):
            raise ValueError("Working Resolution: connect an untrimmed file directly from Load Video.")
        path = video.get_stream_source()
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError("Working Resolution: connect an untrimmed file directly from Load Video.")
        result = _decode(os.fspath(path), int(working_resolution[:-1]), prevent_upscaling, deliver_at_source_resolution)
        src = result[-1]
        delivery = src.size if src.native else src.working
        report = (f"{src.count} frames. Source %dx%d, working %dx%d, delivery %dx%d."
                  % (*src.size, *src.working, *delivery))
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


def _delivery(source, images, track, coverage, ground_mask, replace_ground, monochrome, matte=None):
    """Return a fresh iterator for each encode. Only the current plate frame is composited at full size. With
    alpha=True each frame also carries the matte as a fourth channel, and chunks.cut records, frame by frame, the share
    of the matte cut where it reaches past the coverage. With no track the coverage lies on the frames themselves. The
    images can end before the source does, as when a render is shorter than its film."""
    w, h = source.size
    pw, ph = source.working
    n = images.shape[0]
    if coverage is None:
        raise ValueError("Write Video: to write at the source's size, connect coverage: the mask of everything the "
                         "workflow changed. Or turn off deliver_at_source_resolution on Working Resolution.")
    if tuple(images.shape[1:3]) != (ph, pw) or n > source.count:
        raise ValueError("Write Video: images are %d frames of %dx%d, but Working Resolution gave %d of %dx%d. Connect "
                         "the finished frames of the shot that source comes from."
                         % (n, images.shape[2], images.shape[1], source.count, pw, ph))
    if track is None:
        if tuple(coverage.shape[1:]) != (ph, pw):
            raise ValueError("Write Video: coverage is %dx%d, but the images are %dx%d. If the coverage is on a "
                             "stabilized canvas, connect its camera track."
                             % (coverage.shape[2], coverage.shape[1], pw, ph))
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
    cut = {}

    def chunks(alpha=False):
        if _stamp(source.path) != source.stamp:
            raise ValueError("Write Video: source file changed. Reload the clip.")
        edge = _frame_edge((pw, ph), scale, (w, h)) if alpha else None
        with av.open(source.path) as container:
            count = 0
            for t, frame in enumerate(container.decode(video=0)):
                if t == n:
                    if n == source.count:
                        raise ValueError("Write Video: unexpected extra source frames.")
                    break
                count += 1
                raw = _rgb(frame, source.size)
                plate = raw.astype(np.float32)
                plate *= 1 / np.iinfo(raw.dtype).max
                if monochrome:
                    plate = (plate @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
                mask = coverage[t % len(coverage)].float().cpu().numpy()
                if replace_ground:
                    mask = np.maximum(mask, ground_mask[t % len(ground_mask)].float().cpu().numpy())
                transform = scale @ np.linalg.inv(_shifted(track, t, ox, oy))
                rgb = _native_frame(plate, images[t, ..., :3].float().cpu().numpy(), mask, transform)
                if alpha:
                    a, cut[t] = _native_matte(matte[t].float().cpu().numpy(), mask, transform, (w, h), edge)
                    rgb = np.concatenate([rgb, a[..., None].astype(np.float32)], axis=2)
                np.rint(rgb * 65535, out=rgb)
                yield rgb.astype("<u2")[None]
                del plate, raw, rgb
            if count != n:
                raise ValueError("Write Video: source ended early.")
    chunks.cut = cut
    return chunks
