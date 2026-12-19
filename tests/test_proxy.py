"""Working-size decode and source-size delivery through the actual PyAV writer."""
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from filmcomp import write
from filmcomp.proxy import _decode, _delivery, _size


@pytest.mark.parametrize("size,expected", [
    ((640, 480), (640, 480)), ((1920, 1080), (1280, 720)), ((2048, 1080), (1366, 720)),
    ((3840, 2160), (1280, 720)), ((2160, 3840), (720, 1280)),
])
def test_size(size, expected):
    assert _size(*size, 720, True) == expected
    assert _size(640, 480, 720, False) == (960, 720)


@pytest.fixture
def shot(tmp_path):
    path = str(tmp_path / "plate.mov")
    audio = {"waveform": torch.zeros(1, 2, 6000), "sample_rate": 48000}
    plate = torch.full((3, 96, 160, 3), 0.2)
    plate[:, :, ::2, :] = 0.8
    write._write(path, plate, "24000/1001", next(iter(write.FORMATS)), audio)
    return path


@pytest.mark.parametrize("native", [True, False])
def test_master_and_review(shot, tmp_path, monkeypatch, native):
    images, audio, fps, source = _decode(shot, 48, True, native)
    assert images.shape == (3, 48, 80, 3)
    assert audio["waveform"].shape == (1, 2, 6000)
    assert fps == pytest.approx(24000 / 1001)
    track = dict(width=80, height=48, matrices=[np.eye(3)] * 3)
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 18:30, 30:50] = 1
    monkeypatch.setattr(write.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: (str(tmp_path), "test", 1, "", ""))
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=False))
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None))
    write.WriteVideo.execute(images.fill_(1), fps, "test", next(iter(write.FORMATS)), True,
                             audio, source, track, coverage)
    for extension in (".mov", "review.mp4"):
        with av.open(str(tmp_path / ("test_00001_" + extension))) as container:
            assert container.streams.video[0].average_rate == Fraction(24000, 1001)
            assert container.streams.audio[0].codec_context.sample_rate == 48000
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
            assert len(frames) == 3
            assert frames[0].shape[:2] == ((96, 160) if native else (48, 80))
            if native:
                assert frames[0][48, 80].mean() > 240
                assert frames[0][:, :20].std() > 50  # original stripes survive outside the patch


@pytest.mark.parametrize("bits,pix_fmt", [(8, "yuv420p"), (10, "yuv420p10le")])
@pytest.mark.parametrize("edge", [96, 48])
def test_decode_keeps_the_level_in_the_file(tmp_path, bits, pix_fmt, edge):
    # swscale's integer conversion to RGB reads an 8-bit clip 1 to 2 codes too dark, over the whole frame
    path = str(tmp_path / "gray.mkv")
    level = 118 << (bits - 8)  # limited range: (118 - 16) / 219
    neutral = 128 << (bits - 8)
    with av.open(path, "w") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.width, stream.height, stream.pix_fmt = 160, 96, pix_fmt
        stream.codec_context.color_range = 1
        stream.codec_context.colorspace = 1
        frame = av.VideoFrame(160, 96, pix_fmt)
        frame.color_range, frame.colorspace = 1, 1
        for plane, value in zip(frame.planes, (level, neutral, neutral)):
            size = plane.buffer_size // (bits + 7 >> 3)
            plane.update(np.full(size, value, np.uint8 if bits == 8 else "<u2").tobytes())
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    images, _, _, _ = _decode(path, edge, True, False)
    assert images.shape[1] == edge
    assert float(images.mean()) * 255 == pytest.approx(102 / 219 * 255, abs=0.6)


def test_coverage_on_the_frames_needs_no_track(shot):
    images, _, _, source = _decode(shot, 48, True, True)
    coverage = torch.zeros(3, 48, 80)
    for t in range(3):
        coverage[t, 18:30, 10 + 20 * t:20 + 20 * t] = 1
    track = dict(width=80, height=48, matrices=[np.eye(3)] * 3)
    images.fill_(1)
    frames = [f[0] for f in _delivery(source, images, None, coverage, None, False, False)()]
    for t, frame in enumerate(frames):
        assert frame[48, 30 + 40 * t].min() == 65535
    expected = [f[0] for f in _delivery(source, images, track, coverage, None, False, False)()]
    np.testing.assert_array_equal(frames, expected)
    plain = [f[0] for f in _delivery(source, images, None, torch.zeros(1, 48, 80), None, False, False)()]
    np.testing.assert_array_equal(frames[0][:, 80:], plain[0][:, 80:])  # the film outside the coverage


def test_images_can_end_before_the_source(shot):
    images, _, _, source = _decode(shot, 48, True, True)
    coverage = torch.ones(3, 48, 80)
    assert len(list(_delivery(source, images[:2], None, coverage, None, False, False)())) == 2
    with pytest.raises(ValueError, match="4 frames"):
        _delivery(source, images[[0, 1, 2, 2]], None, coverage, None, False, False)


def test_stabilized_and_ground_masks(shot):
    images, _, _, source = _decode(shot, 48, True, True)
    matrix = np.eye(3)
    matrix[0, 2] = -16
    track = dict(width=80, height=48, matrices=[np.eye(3), matrix, np.eye(3)])
    mask = torch.zeros(1, 48, 96)
    mask[:, 10:20, 30:40] = 1
    ground = torch.zeros_like(mask)
    ground[:, 35:] = 1
    for enabled in (False, True):
        chunks = _delivery(source, images.fill_(1), track, mask, ground, enabled, False)
        first, second, _ = chunks()
        assert first[0, 30, 38].min() == 65535
        assert second[0, 30, 38].max() < 60000
        assert second[0, 30, 70].min() == 65535
        assert (first[0, 90, 38].min() == 65535) == enabled
    with pytest.raises(ValueError, match="track"):
        _delivery(source, images, None, mask, None, False, False)
    with pytest.raises(ValueError, match="coverage"):
        _delivery(source, images, track, None, None, False, False)
    with open(shot, "ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        next(chunks())
