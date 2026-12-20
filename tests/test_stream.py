"""A chunk boundary must not become a shot boundary, even when a chunk holds just one frame."""
from fractions import Fraction
import json
import os
import subprocess
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from filmcomp import profile, proxy, stream, write
from filmcomp.finish import FinishShot


RATE = Fraction(30000, 1001)
MASTER = next(iter(write.FORMATS))


def video(path):
    return SimpleNamespace(get_active_trim_window=lambda: (0.0, 0.0), get_stream_source=lambda: path)


@pytest.fixture(autouse=True)
def runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(stream.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream.comfy.model_management, "get_free_memory", lambda dev: 4 << 30)
    monkeypatch.setattr(stream.io, "NodeOutput", lambda *args, **kw: args)
    monkeypatch.setattr(stream.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(stream.folder_paths, "get_save_image_path",
                        lambda prefix, *_: (str(tmp_path), prefix, 1, "", prefix))
    monkeypatch.setattr(write.args, "disable_metadata", False)


@pytest.fixture
def render(tmp_path):
    path = str(tmp_path / "input.mov")
    base = torch.linspace(0.05, 0.95, 96).view(96, 1, 1).expand(96, 144, 3).clone()
    base[24:72, 20:68] = torch.rand(48, 48, 1, generator=torch.Generator().manual_seed(39))
    frames = torch.stack([base.roll(6 * t, 1) for t in range(15)])
    audio = {"sample_rate": 48000, "waveform": torch.linspace(-0.9, 0.9, 25000)[None, None]}
    write._write(path, frames, str(RATE), MASTER, audio)
    return path


@pytest.fixture
def film(tmp_path):
    path = str(tmp_path / "film.mov")
    rng = torch.Generator().manual_seed(123)
    base = torch.tensor([0.18, 0.5, 0.82]).repeat_interleave(64).view(1, 1, 192, 1)
    images = base + torch.tensor([0.02, 0., -0.01]) + torch.randn(13, 128, 192, 3, generator=rng) * 0.028
    write._write(path, images, "24/1", MASTER)
    return path


def collect(clip, step, p, strength=0.65, seed=17, stock=stream.film_grain.FilmGrain.STOCKS[0]):
    lines = []
    clip, add = stream._fit(clip, p, strength, True, True, True, True, True, stock, seed, lines)
    assert add is not None
    return torch.cat([batch.clone() for batch in clip.batches(step, strength, add)])


def test_streamed_profile_matches_finish_shot_at_every_join(render, film):
    reference = proxy._decode(film, 1080, True, False)[0]
    expected_profile = profile._measure_reference(reference, "auto")
    with stream._Clip.scan(video(film), "1080p").samples() as samples:
        p = profile._measure_reference(samples, "auto")
    assert p == expected_profile and p["grain"]
    clip = stream._Clip.scan(video(render), "1080p", 2, 13)
    images = proxy._decode(render, 1080, True, False, 2, 13)[0]
    expected, report = FinishShot.execute(images, reference=reference, strength=0.65, seed=17)
    assert "Motion blur" in report and "Grain (moving" in report
    assert not torch.equal(images, expected)
    for step in (1, 4, 13):
        actual = collect(clip, step, p)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)


def test_file_samples_find_grain_when_every_regular_pair_is_a_repeat(tmp_path):
    # 24 fps in 30 fps. Pairs 0/1, 5/6, ..., 35/36 all hold the same source frame.
    clean = 0.5 + torch.randn(29, 64, 96, 3, generator=torch.Generator().manual_seed(36)) * 0.02
    path = str(tmp_path / "repeated.mov")
    write._write(path, clean[torch.arange(37) * 4 // 5], "30/1", MASTER)
    frames = proxy._decode(path, 1080, True, False)[0]
    with stream._Clip.scan(video(path), "source").samples() as samples:
        grain = stream.profile_grain.measure_scales(samples, True)
    assert grain == stream.profile_grain.measure_scales(frames, True)
    distinct = stream.profile_grain.measure_scales(frames[torch.arange(37) % 5 != 1], True)
    assert grain
    for measured, expected in zip(grain, distinct, strict=True):
        torch.testing.assert_close(torch.tensor(measured["levels"][1]), torch.tensor(expected["levels"][1]),
                                   rtol=0.1, atol=0.02)


@pytest.mark.parametrize("stock", [stream.film_grain.FilmGrain.STOCKS[0], "Super 8 color, home movie",
                                   "16 mm black-and-white, newsreel"])
def test_stock_grain_and_short_clips_match_finish_shot(render, stock):
    for count in (1, 2, 3, 14):
        clip = stream._Clip.scan(video(render), "source", 1, count)
        images = proxy._decode(render, 1080, True, False, 1, count)[0]
        expected, report = FinishShot.execute(images, strength=1., seed=17, stock=stock)
        assert stock in report
        torch.testing.assert_close(collect(clip, 2, None, strength=1., stock=stock), expected, atol=2e-6, rtol=0)


def test_narrow_video_skips_motion_for_the_whole_shot(tmp_path):
    path = str(tmp_path / "narrow.mkv")
    write._write(path, torch.rand(4, 32, 2048, 3), "24/1", "FFV1 10-bit, lossless (.mkv, archive)")
    _, report = stream.FinishVideo.execute(video(path), chunk_size=1, grain=False, filename_prefix="test",
                                           format=write.REVIEW)
    assert "too small for optical flow" in report and "180-degree shutter" not in report


@pytest.mark.parametrize("start,count,frames", [(0, 0, 15), (3, 7, 7), (13, 8, 2)])
def test_both_encoders_keep_frames_audio_and_rate(render, tmp_path, start, count, frames, monkeypatch):
    updates = []
    monkeypatch.setattr(stream.comfy.utils, "ProgressBar",
                        lambda total: SimpleNamespace(update_absolute=lambda n: updates.append((n, total))))
    path, report = stream.FinishVideo.execute(video(render), strength=0, chunk_size=3, start_frame=start,
                                              frame_count=count, filename_prefix="test")
    assert updates == [(min(i + 3, frames), frames) for i in range(0, frames, 3)]
    assert ("Only 2 frames available" in report) == (frames < count)
    assert path == "test_00001_.mov"
    info = json.loads((tmp_path / "test_00001_.json").read_text(encoding="utf8"))
    assert info["frames"] == frames and info["fps"] == str(RATE)
    assert info["start_frame"] == start and info["chunk_size"] == min(frames, 3)
    for filename in [path, info["review"]]:
        with av.open(str(tmp_path / filename)) as c:
            assert c.streams.video[0].average_rate == RATE
            assert len(list(c.decode(video=0))) == frames
            assert len(c.streams.audio) == 1
    images, audio, *_ = proxy._decode(render, 1080, True, False, start, count)
    expected = str(tmp_path / "expected.mov")
    write._write(expected, images, str(RATE), MASTER, audio)
    with av.open(expected) as a, av.open(str(tmp_path / path)) as b:
        for x, y in zip(a.decode(video=0), b.decode(video=0), strict=True):
            assert np.array_equal(x.to_ndarray(format="rgb48le"), y.to_ndarray(format="rgb48le"))
    with av.open(str(tmp_path / path)) as c:
        got = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)
    assert np.array_equal(got, (audio["waveform"][0].numpy() * 32767).round().astype("<i2"))


@pytest.mark.parametrize("fmt", [fmt for fmt, spec in write.FORMATS.items() if "alpha" not in spec])
def test_surround_audio_keeps_all_channels_in_master_and_review(tmp_path, fmt):
    path = str(tmp_path / "surround.mp4")
    frames = torch.rand(8, 64, 96, 3)
    wave = torch.rand(1, 6, 16384, generator=torch.Generator().manual_seed(42)) - 0.5
    # Standard ComfyUI AUDIO has no speaker labels. A six-channel waveform defaults to 5.1.
    write._write(path, frames, "24/1", write.REVIEW, {"waveform": wave, "sample_rate": 48000})
    master, _ = stream.FinishVideo.execute(video(path), format=fmt, chunk_size=2, start_frame=1, frame_count=4,
                                           filename_prefix="test", strength=0)
    for name in [master] + ([] if fmt == write.REVIEW else ["test_00001_review.mp4"]):
        with av.open(str(tmp_path / name)) as c:
            parts = list(c.decode(audio=0))
            assert parts[0].layout.name == "5.1"
            assert sum(part.samples for part in parts) == 8000


@pytest.mark.skipif(os.name != "nt", reason="Windows file permission inheritance")
def test_staged_outputs_inherit_the_same_permissions_as_direct_writes(tmp_path, render):
    def inherited(path):
        return subprocess.check_output(["icacls", str(path)]).count(b"(I)")

    direct = tmp_path / "direct.json"
    direct.touch()
    expected = inherited(direct)
    if not expected:
        pytest.skip("The test directory has no inheritable permissions")
    stream.FinishVideo.execute(video(render), strength=0, filename_prefix="test")
    for suffix in [".mov", "review.mp4", ".json"]:
        assert inherited(tmp_path / ("test_00001_" + suffix)) == expected


@pytest.mark.parametrize("resolution", ["source", "1080p"])
def test_odd_reference_is_measured_but_an_odd_render_is_refused(tmp_path, render, resolution):
    path = str(tmp_path / "odd.mov")
    with av.open(path, "w") as container:
        codec = container.add_stream("png", rate=24)
        codec.codec_context.width, codec.codec_context.height = 97, 65
        codec.codec_context.pix_fmt = "rgb24"
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((65, 97, 3), 90 + i, dtype=np.uint8), format="rgb24")
            container.mux(codec.encode(frame))
        container.mux(codec.encode())
    _, report = stream.FinishVideo.execute(video(render), reference=video(path), working_resolution=resolution,
                                           filename_prefix="test", motion_blur=False, grain=False)
    assert "Measured the reference across 3 frames" in report and "144 x 96" in report
    with pytest.raises(ValueError, match="render.*97x65.*even dimensions"):
        stream.FinishVideo.execute(video(path), working_resolution=resolution, filename_prefix="odd")


def test_reference_export_and_saved_profile(render, film, tmp_path):
    p = profile.AnalyzeFilm.execute(proxy._decode(film, 1080, True, False)[0])[0]
    for prefix, inputs in [("reference", {"reference": video(film)}), ("profile", {"profile": p})]:
        path, report = stream.FinishVideo.execute(video(render), **inputs, filename_prefix=prefix, chunk_size=4,
                                                  review_copy=False, include_audio=False, format=write.REVIEW)
        assert "4 chunks" in report and "Grain (moving" in report
        assert path.endswith(".mp4")
        with av.open(str(tmp_path / path)) as c:
            assert not c.streams.audio and len(list(c.decode(video=0))) == 15
    assert len(list(tmp_path.glob("*.mp4"))) == 2


def test_integer_rate_is_written_once(film, tmp_path):
    stream.FinishVideo.execute(video(film), strength=0, review_copy=False, filename_prefix="film24")
    info = json.loads((tmp_path / "film24_00001_.json").read_text(encoding="utf8"))
    assert info["fps"] == "24/1"


def test_auto_size_responds_to_memory_and_resolution(monkeypatch):
    monkeypatch.setattr(stream.comfy.model_management, "get_free_memory", lambda dev: 2 << 30)
    n = stream._chunk_size(1920, 1080, 0)
    assert 1 < n < stream._chunk_size(1280, 720, 0) <= 64
    monkeypatch.setattr(stream.comfy.model_management, "get_free_memory", lambda dev: 10 << 20)
    assert stream._chunk_size(1920, 1080, 0) == 1
    assert stream._chunk_size(1920, 1080, 5) == 5


def test_window_reuses_storage_and_reads_each_frame_once(render, monkeypatch):
    clip = stream._Clip.scan(video(render), "1080p")
    seen = []
    rgb = proxy._rgb

    def record(frame, size):
        seen.append(frame.pts)
        return rgb(frame, size)

    monkeypatch.setattr(proxy, "_rgb", record)
    clip, _ = stream._fit(clip, None, 1, False, False, False, True, False, None, 0, [])
    windows = []
    for batch in clip.batches(4, 1, None):
        storage = batch.untyped_storage()
        assert storage.nbytes() == (4 + 2) * 96 * 144 * 12
        windows.append(storage.data_ptr())
    assert len(windows) == 4 and len(set(windows)) == 1
    assert len(seen) == len(set(seen)) == 15


def test_existing_output_is_preserved(render, tmp_path):
    target = tmp_path / "existing_00001_.mov"
    target.write_bytes(b"other export")
    with pytest.raises(FileExistsError):
        stream.FinishVideo.execute(video(render), strength=0, filename_prefix="existing", frame_count=2)
    assert target.read_bytes() == b"other export"
    assert not list(tmp_path.glob("existing*.json"))


def test_interrupt_leaves_no_partial_files(render, tmp_path, monkeypatch):
    before = set(tmp_path.iterdir())

    def cancel(*args):
        raise InterruptedError("cancelled after a chunk")

    monkeypatch.setattr(stream.comfy.utils, "ProgressBar", lambda total: SimpleNamespace(update_absolute=cancel))
    with pytest.raises(InterruptedError):
        stream.FinishVideo.execute(video(render), strength=0, chunk_size=2, filename_prefix="cancelled")
    assert set(tmp_path.iterdir()) == before


def test_bad_inputs_and_changed_source(render):
    node = stream.FinishVideo
    with pytest.raises(ValueError, match="Load Video"):
        node.execute(None)
    with pytest.raises(ValueError, match="reference or profile"):
        node.execute(video(render), reference=video(render), profile={})
    with pytest.raises(ValueError, match="start_frame"):
        node.execute(video(render), start_frame=15)
    with pytest.raises(ValueError, match="chunk_size"):
        node.execute(video(render), chunk_size=-1)
    clip = stream._Clip.scan(video(render), "source")
    with open(render, "ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        next(clip.batches(2, 0, None))
