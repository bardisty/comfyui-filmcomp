"""Write Video's encoding: every format keeps the frame count, the exact rate, the BT.709 tags and all of the audio,
and the conversion keeps 16-bit precision."""
from fractions import Fraction

import av
import numpy as np
import pytest
import torch

from filmcomp.write import FORMATS, _write

N, H, W = 12, 64, 96
RATE = "24000/1001"
SR = 48000


def _audio(samples, channels=2):
    t = torch.arange(samples) / SR
    wave = torch.stack([0.5 * torch.sin(2 * torch.pi * 440 * (c + 1) * t) for c in range(channels)])
    return {"sample_rate": SR, "waveform": wave[None]}


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_every_format_keeps_frames_rate_tags_and_audio(tmp_path, fmt):
    spec = FORMATS[fmt]
    path = str(tmp_path / ("shot." + spec["ext"]))
    samples = int(SR * N * Fraction(RATE) ** -1) - 700        # the audio ends a little before the video
    _write(path, torch.rand(N, H, W, 3), RATE, fmt, _audio(samples))
    with av.open(path) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        assert v.codec_context.codec.id == av.Codec(spec["codec"], "w").id and v.codec_context.pix_fmt == spec["pix"]
        assert v.average_rate == Fraction(RATE)
        frames = list(c.decode(v))
        f = frames[0]
        assert (f.color_range, f.colorspace, f.color_primaries, f.color_trc) == (1, 1, 1, 1)   # tv, bt709 x3
        c.seek(0)
        got = sum(fr.samples for fr in c.decode(a))
    assert len(frames) == N
    assert a.codec_context.name == spec["audio"][0] and a.codec_context.channels == 2
    assert got == samples


def _ffv1_planes(path, images, frames=None):
    """Write images as FFV1 and read back the Y, U and V planes: of the first frame, or stacked over frames."""
    _write(path, images, RATE, "FFV1 10-bit, lossless (.mkv, archive)")
    with av.open(path) as c:
        decoded = list(c.decode(video=0))
    planes = [[np.frombuffer(bytes(p), "<u2").reshape(f.height, -1)[:, :f.width] for p in f.planes] for f in decoded]
    return planes[0] if frames is None else [np.stack([fp[i] for fp in planes]) for i in range(3)]


def test_conversion_keeps_more_than_8_bits(tmp_path):
    """A 16-bit ramp lands on nearly every 10-bit luma code; an 8-bit path would use about a quarter of them."""
    ramp = torch.linspace(0, 1, 1024).view(1, 1, 1024, 1).expand(1, 2, 1024, 3).contiguous()
    y = _ffv1_planes(str(tmp_path / "ramp.mkv"), ramp)[0][0]
    assert len(np.unique(y)) > 850


def test_decoded_frames_come_back_on_their_codes(tmp_path):
    """Untouched pixels must survive the trip through ComfyUI. ComfyUI decodes video with swscale to float RGB
    (gbrpf32le), and Write Video's conversion is its exact inverse, so writing the decoded frames again lands every
    pixel on the code it came from. A textbook BT.709 matrix would not: swscale's 16-bit RGB scale is about 256/255 off
    it, and on a real 8-bit plate the textbook matrix left only about half the luma on its code."""
    rng = np.random.default_rng(0)
    first = str(tmp_path / "plate.mkv")
    _write(first, torch.from_numpy(rng.uniform(0.05, 0.95, (3, H, W, 3)).astype(np.float32)), RATE,
           "FFV1 10-bit, lossless (.mkv, archive)")
    with av.open(first) as c:
        frames = list(c.decode(video=0))
    rgb = np.stack([f.to_ndarray(format="gbrpf32le") for f in frames])    # as ComfyUI's video loader decodes
    planes = [np.stack([np.frombuffer(bytes(f.planes[i]), "<u2").reshape(f.height, -1)[:, :f.width] for f in frames])
              for i in range(3)]
    again = _ffv1_planes(str(tmp_path / "again.mkv"), torch.from_numpy(rgb), frames=len(frames))
    for want, got in zip(planes, again):
        assert np.array_equal(want, got)


def test_odd_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="even width and height"):
        _write(str(tmp_path / "odd.mov"), torch.rand(2, 63, 96, 3), RATE, next(iter(FORMATS)))


def test_encoder_errors_name_the_node(tmp_path):
    with pytest.raises(RuntimeError, match="Write Video: couldn't write"):
        _write(str(tmp_path / "missing" / "shot.mov"), torch.rand(2, H, W, 3), RATE, next(iter(FORMATS)))


def test_preview_requests_only_connected_inputs_when_enabled(monkeypatch):
    from filmcomp import write

    preview = write.PreviewVideo
    assert preview.check_lazy_status(images=None) == ["images"]
    assert preview.check_lazy_status(enabled=True, images=None, mask=None) == ["images", "mask"]
    assert preview.check_lazy_status(enabled=True, images=object(), mask=None) == ["mask"]
    assert preview.check_lazy_status(enabled=False, images=None, mask=None) == []
    monkeypatch.setattr(write.ui, "PreviewVideo", lambda files: files)
    monkeypatch.setattr(write.io, "NodeOutput", lambda ui: ui)
    assert preview.execute(None, 24, 832, enabled=False) == []
