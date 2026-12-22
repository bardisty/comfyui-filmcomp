"""Working Resolution should estimate its own CPU image batch before decoding any frames."""

from fractions import Fraction
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from filmcomp import memory, proxy


MIB = 1024**2
GIB = 1024**3
MEDIA = Path(__file__).resolve().parents[1] / "example_workflows" / "media"
RENDER = "convertible_h3_render.mp4"


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.setattr(memory.folder_paths, "get_input_directory", lambda: str(MEDIA))
    monkeypatch.setattr(memory.folder_paths, "filter_files_content_types", lambda files, _: files)
    monkeypatch.setattr(memory.comfy.model_management, "get_free_memory", lambda device: 16 * GIB)
    memory._probe.cache_clear()

    def check(**kwargs):
        query = dict(file=RENDER, working_resolution="1080p", prevent_upscaling="true", start_frame="0", frame_count="0")
        return memory._preview({**query, **kwargs})

    return check


def test_estimate_changes_with_range_and_resolution(preview):
    full = preview()
    assert full == dict(memory="810.0 MiB", available="16.00 GiB", selection="90 frames at 1024×768")
    assert preview(start_frame="50", frame_count="12")["memory"] == "108.0 MiB"
    assert preview(start_frame="50", frame_count="12", working_resolution="480p")["memory"] == "42.2 MiB"
    assert preview(start_frame="50")["memory"] == "360.0 MiB"
    assert preview(prevent_upscaling="false")["selection"] == "90 frames at 1440×1080"
    assert preview(file="convertible.mp4")["memory"] == "828.0 MiB"


def test_estimated_size_matches_actual_decode(preview):
    estimate = preview(start_frame="88", frame_count="20", working_resolution="540p")
    batch, *_ = proxy._decode(str(MEDIA / RENDER), 540, True, False, 88, 20)
    assert estimate["memory"] == proxy._memory_size(batch.nbytes)
    assert "2 frames remain" in estimate["notice"]
    assert "start_frame" in preview(start_frame="90")["notice"]


def test_source_estimates_the_clips_own_size_and_still_suggests_smaller_ones(preview, monkeypatch):
    assert preview(working_resolution="source") == preview(working_resolution="1080p")
    assert preview(working_resolution="source", prevent_upscaling="false")["selection"] == "90 frames at 1024×768"
    monkeypatch.setattr(memory.comfy.model_management, "get_free_memory", lambda device: 600 * MIB)
    assert "360p" in preview(working_resolution="source")["suggestion"]


@pytest.mark.parametrize("size,resolution,native,stops", [
    ((853, 480), "source", False, True), ((853, 480), "720p", False, True), ((853, 480), "360p", False, False),
    ((853, 480), "360p", True, True), ((854, 480), "source", True, False),
])
def test_an_odd_size_shows_before_the_run_when_decoding_would_stop(size, resolution, native, stops):
    result = memory._estimate((*size, 10, False), resolution, True, 0, 0, 16 * GIB, native)
    assert ("even width and height" in result.get("warning", "")) == stops
    # the same rule as _decode's
    working = proxy._size(*size, proxy._edge(resolution), True)
    assert any(d % 2 for d in (size if native else working)) == stops


def test_cache_file_metadata_but_refresh_available_cpu_memory(preview, monkeypatch):
    assert "warning" not in preview()
    calls = []

    def available(device):
        calls.append(device.type)
        return 600 * MIB

    monkeypatch.setattr(memory.comfy.model_management, "get_free_memory", available)
    result = preview()
    assert calls == ["cpu"]
    assert "exceeds" in result["warning"]
    assert "360p" in result["suggestion"] and "frame_count 33" in result["suggestion"]
    assert "warning" not in preview(frame_count="33")
    assert "warning" not in preview(working_resolution="360p")
    assert memory._probe.cache_info().misses == 1
    monkeypatch.setattr(memory, "_stamp", lambda path: (123, 456))
    preview()
    assert memory._probe.cache_info().misses == 2


def test_memory_counter_unavailable_still_estimates_batch(preview, monkeypatch):
    def unavailable(device):
        raise OSError

    monkeypatch.setattr(memory.comfy.model_management, "get_free_memory", unavailable)
    result = preview(start_frame="89", frame_count="10")
    assert result["memory"] == "9.0 MiB" and result["available"] is None
    assert "1 frame remains" in result["notice"]
    assert "warning" not in result


def test_decoder_headroom_and_extremely_low_ram():
    args = ((1024, 768, 90, False), "1080p", True, 0, 0)
    assert "Decoding" in memory._estimate(*args, GIB)["warning"]
    small = memory._estimate(*args, MIB)
    assert "Free RAM" in small["suggestion"] and "frame_count 0" not in small["suggestion"]
    assert "warning" not in memory._estimate(*args, None)


def test_duration_fallback_and_rotation_read_only_the_header(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.touch()
    codec = SimpleNamespace(width=1920, height=1080, coded_side_data={"display_matrix": struct.pack("=ii", 0, -65536)})
    stream = SimpleNamespace(codec_context=codec, frames=0, duration=3003, time_base=Fraction(1, 1000),
                             average_rate=Fraction(30000, 1001))
    container = MagicMock()
    container.streams.video = [stream]
    monkeypatch.setattr(memory.av, "open", MagicMock(**{"return_value.__enter__.return_value": container}))
    metadata = memory._probe(path, (123, 456))
    assert metadata == (1080, 1920, 90, True)
    result = memory._estimate(metadata, "720p", True, 50, 0, 8 * GIB)
    assert result["selection"] == "About 40 frames at 720×1280"
    stream.duration = None
    container.duration = None
    metadata = memory._probe(path, (123, 457))
    assert "Set frame_count" in memory._estimate(metadata, "720p", True, 0, 0, GIB)["notice"]
    capped = memory._estimate(metadata, "720p", True, 0, 12, GIB)
    assert capped["selection"].startswith("Up to 12 frames")
    container.decode.assert_not_called()
    container.demux.assert_not_called()


@pytest.mark.parametrize("inputs", [
    {"start_frame": "-1"}, {"frame_count": "-1"}, {"frame_count": "0.5"},
    {"working_resolution": "8K"}, {"prevent_upscaling": "unknown"},
    {"file": "../clip.mp4"}, {"file": "C:/clip.mp4"}, {"file": "https://example.com/clip.mp4"},
    {"file": "/clip.mp4"}, {"file": "missing.mp4"},
])
def test_invalid_selection_does_not_open_video(preview, inputs, monkeypatch):
    monkeypatch.setattr(memory.av, "open", lambda *_a, **_kw: pytest.fail("opened invalid video"))
    with pytest.raises(ValueError):
        preview(**inputs)
