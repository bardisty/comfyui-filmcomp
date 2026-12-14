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


def _ffv1_planes(path, images):
    _write(path, images, RATE, "FFV1 10-bit, lossless (.mkv, archive)")
    with av.open(path) as c:
        f = next(c.decode(video=0))
    return [np.frombuffer(bytes(p), "<u2").reshape(f.height, -1)[:, :f.width] for p in f.planes]


def test_conversion_keeps_more_than_8_bits(tmp_path):
    """A 16-bit ramp lands on nearly every 10-bit luma code; an 8-bit path would use about a quarter of them."""
    ramp = torch.linspace(0, 1, 1024).view(1, 1, 1024, 1).expand(1, 2, 1024, 3).contiguous()
    y = _ffv1_planes(str(tmp_path / "ramp.mkv"), ramp)[0][0]
    assert len(np.unique(y)) > 850


@pytest.mark.xfail(strict=True, reason="swscale's 16-bit RGB to YUV has a gain about 256/255 too high: white lands on "
                                       "943 instead of 940 and mid gray on 504 instead of 502, as with the ffmpeg "
                                       "program before")
def test_gray_lands_on_its_10_bit_code_value(tmp_path):
    """16-bit mid gray must come out as Y = 64 + 876 * 0.5 = 502 in 10-bit limited range, with neutral chroma."""
    planes = _ffv1_planes(str(tmp_path / "gray.mkv"), torch.full((2, H, W, 3), 0.5))
    assert np.all(planes[0] == 502)
    assert np.all(planes[1] == 512) and np.all(planes[2] == 512)


def test_odd_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="even width and height"):
        _write(str(tmp_path / "odd.mov"), torch.rand(2, 63, 96, 3), RATE, next(iter(FORMATS)))


def test_encoder_errors_name_the_node(tmp_path):
    with pytest.raises(RuntimeError, match="Write Video: couldn't write"):
        _write(str(tmp_path / "missing" / "shot.mov"), torch.rand(2, H, W, 3), RATE, next(iter(FORMATS)))
