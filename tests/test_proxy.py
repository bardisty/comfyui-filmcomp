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
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None), raising=False)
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
    with open(shot, "ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        next(chunks())
