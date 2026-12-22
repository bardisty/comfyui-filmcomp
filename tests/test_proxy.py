"""Working-size decode and source-size delivery through the actual PyAV writer."""
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from filmcomp import proxy, write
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


@pytest.fixture
def numbered(tmp_path):
    """Distinct frames and samples, with a fractional number of samples per frame and an audio tail."""
    path = str(tmp_path / "numbered.mov")
    frames = torch.linspace(0.05, 0.95, 12)[:, None, None, None].expand(12, 64, 96, 3)
    audio = {"sample_rate": 48000, "waveform": torch.linspace(-0.9, 0.9, 20000)[None, None]}
    write._write(path, frames, "30000/1001", next(iter(write.FORMATS)), audio)
    return path


@pytest.mark.parametrize("start,count,end", [(0, 1, 1), (4, 5, 9), (9, 0, 12), (10, 30, 12), (11, 1, 12)])
def test_range_matches_full_decode_and_audio(numbered, start, count, end):
    full, sound, fps, _ = _decode(numbered, 32, True, False)
    assert sound["waveform"].shape[-1] == 20000  # zero/zero preserves the audio tail
    images, audio, rate, source = _decode(numbered, 32, True, False, start, count)
    assert (source.start_frame, source.count, source.size, source.working) == (start, end - start, (96, 64), (48, 32))
    assert rate == fps == pytest.approx(30000 / 1001)
    assert torch.equal(images, full[start:end])
    assert audio["sample_rate"] == sound["sample_rate"]
    samples = Fraction(48000 * 1001, 30000)
    assert torch.equal(audio["waveform"], sound["waveform"][:, :, round(start * samples):round(end * samples)])


def test_adjacent_ranges_do_not_duplicate_or_drop_audio(numbered):
    # Rounding each frame's duration independently would duplicate samples.
    waves = [_decode(numbered, 32, True, False, i, 1)[1]["waveform"] for i in range(12)]
    combined = _decode(numbered, 32, True, False, 0, 12)[1]["waveform"]
    assert torch.equal(torch.cat(waves, dim=-1), combined)


@pytest.mark.parametrize("delay", [-2500, 2500])
def test_range_respects_audio_track_offset(numbered, delay):
    # Use the same samples with video starting earlier or later than audio.
    origin, rate = Fraction(-delay, 48000), Fraction(30000, 1001)
    full = proxy._audio(numbered, origin, 0, None)["waveform"]
    selected = proxy._audio(numbered, origin, 1 / rate, 5 / rate)["waveform"]
    assert torch.equal(selected, full[:, :, round(48000 / rate):round(5 * 48000 / rate)])
    if delay > 0:
        assert torch.count_nonzero(selected[..., :delay - round(48000 / rate)]) == 0
        silent = proxy._audio(numbered, origin, 0, 1 / rate)["waveform"]
        assert torch.equal(silent, full[:, :, :round(48000 / rate)])
    else:
        assert proxy._audio(numbered, origin, 11 / rate, 12 / rate) is None


def test_range_does_not_convert_unselected_frames(numbered, monkeypatch):
    convert = proxy._rgb
    converted = []

    def record(frame, size):
        converted.append(frame.pts)
        return convert(frame, size)

    monkeypatch.setattr(proxy, "_rgb", record)
    _decode(numbered, 32, True, True, 7, 2)
    assert len(converted) == 2


def test_range_falls_back_to_counting_if_seek_is_unreliable(numbered, monkeypatch):
    selected, _, _, source = _decode(numbered, 64, True, True, 3, 4)
    monkeypatch.setattr(proxy, "_seek", lambda *args: None)
    with proxy._reread(numbered, source.start_frame, source.start_pts) as frames:
        first = proxy._rgb(next(frames), source.size)
    np.testing.assert_array_equal(first, (selected[0].numpy() * 65535).round())


def test_seek_between_keyframes_with_nonzero_first_timestamp():
    # The film has a nonzero starting PTS. Frame 50 is not a keyframe.
    path = str(Path(__file__).resolve().parents[1] / "example_workflows/media/convertible.mp4")
    full = _decode(path, 96, True, False)[0]
    frames, audio, _, source = _decode(path, 96, True, False, 50, 12)
    assert torch.equal(frames, full[50:62])
    assert audio is None
    with proxy._reread(path, 50, source.start_pts) as decoded:
        first = proxy._rgb(next(decoded), source.working)
    np.testing.assert_array_equal(first, (frames[0].numpy() * 65535).round())


@pytest.mark.parametrize("pts", [None, 40, 20])
def test_unreliable_timestamps_disable_seeking_and_keep_frame_order(pts):
    frames = [SimpleNamespace(pts=t, time_base=Fraction(1, 1000)) for t in (0, 40, pts, 120)]
    timing = proxy._Timeline(Fraction(25), True)
    assert list(timing.select(frames, 1, 2, "test")) == frames[1:3]
    assert timing.target(0) is None and "WARNING" in timing.warning
    assert (timing.start, timing.stop) == (Fraction(1, 25), Fraction(3, 25))


def test_last_frame_hold_counts_toward_the_selected_duration():
    frames = [SimpleNamespace(pts=t, time_base=Fraction(1, 1000), duration=d)
              for t, d in [(0, 40), (40, 40), (80, 120)]]
    timing = proxy._Timeline(Fraction(25), True)
    assert list(timing.select(frames, 1, 2, "test")) == frames[1:]
    assert timing.rate == Fraction(25, 2) and timing.stop == Fraction(1, 5)


@pytest.mark.parametrize("start,count", [(-1, 3), (0, -1), (12, 1), (100, 0)])
def test_bad_range_names_the_control(numbered, start, count):
    with pytest.raises(ValueError, match="frame_count" if count < 0 else "start_frame"):
        _decode(numbered, 32, True, True, start, count)


def test_range_native_delivery_starts_on_original_frame_with_local_masks(numbered):
    full, _, _, _ = _decode(numbered, 64, True, True)
    images, _, _, source = _decode(numbered, 32, True, True, 5, 4)
    mask = torch.zeros(4, 32, 48)
    mask[0, 8:24, 12:36] = 1
    track = dict(width=48, height=32, matrices=[np.eye(3)] * 4)
    chunks = _delivery(source, images.fill_(1), track, mask, None, False, False)
    expected = (full[5:9].numpy() * 65535).round().astype("<u2")
    for _ in range(2):  # master and review reopen the original independently
        frames = np.concatenate(list(chunks()))
        assert frames[0, 32, 48].min() == 65535
        np.testing.assert_array_equal(frames[:, :, :8], expected[:, :, :8])
        np.testing.assert_array_equal(frames[1:], expected[1:])
    shorter = _delivery(source, images[:2], track, mask, None, False, False)
    np.testing.assert_array_equal(np.concatenate(list(shorter())), frames[:2])


def _report(monkeypatch, path, *settings):
    video = SimpleNamespace(get_active_trim_window=lambda: (0.0, 0.0), get_stream_source=lambda: path)
    monkeypatch.setattr(proxy.ui, "PreviewText", lambda text: text)
    monkeypatch.setattr(proxy.io, "NodeOutput", lambda *args, ui: (args, ui))
    return proxy.WorkingResolution.execute(video, *settings)


def test_report_gives_the_size_a_whole_shot_export_will_have(numbered, monkeypatch):
    """The node can't see whether coverage reaches Write Video, so a scaled clip gets both sizes. The clip is 96x64."""
    monkeypatch.setattr(proxy, "RESOLUTIONS", ["32p"])
    _, report = _report(monkeypatch, numbered, "32p", True, True)
    assert "An export of the whole shot is 48x32. For a larger one, raise working_resolution." in report
    assert "A repair with source and coverage connected to Write Video exports at 96x64." in report
    _, report = _report(monkeypatch, numbered, "32p", True, False)
    assert "Exports are 48x32." in report and "turn on deliver_at_source_resolution" in report
    for native in (True, False):    # nothing was scaled, so there is nothing to advise
        _, report = _report(monkeypatch, numbered, "360p", True, native)
        assert report.endswith("Source 96x64, delivery 96x64.")
    _, report = _report(monkeypatch, numbered, "128p", False, False)
    assert "Exports are 192x128." in report and "larger" not in report


def test_source_keeps_the_clips_own_size(numbered, monkeypatch):
    full = _decode(numbered, 64, True, False)[0]
    for prevent in (True, False):
        (images, *_, source), report = _report(monkeypatch, numbered, "source", prevent, True)
        assert torch.equal(images, full) and source.working == source.size == (96, 64)
        assert report.endswith("Source 96x64, delivery 96x64.")


def test_working_resolution_defaults_and_short_range_report(numbered, monkeypatch):
    video = SimpleNamespace(get_active_trim_window=lambda: (0.0, 0.0), get_stream_source=lambda: numbered)
    monkeypatch.setattr(proxy.ui, "PreviewText", lambda text: text)
    monkeypatch.setattr(proxy.io, "NodeOutput", lambda *args, ui: (args, ui))
    node = proxy.WorkingResolution.execute
    full, _ = node(video, "360p", True, True)
    assert full[0].shape[0] == 12 and full[3].start_frame == 0
    result, report = node(video, "360p", True, True, start_frame=9, frame_count=10)
    assert torch.equal(result[0], full[0][9:])
    assert report.startswith("WARNING:") and "9 to 11" in report and "MiB" in report
    video.get_active_trim_window = lambda: (0.1, 0.2)
    with pytest.raises(ValueError, match="untrimmed"):
        node(video, "360p", True, True, start_frame=1, frame_count=2)
