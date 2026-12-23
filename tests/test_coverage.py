"""At source size Write Video keeps the original film outside coverage. An edit that reaches past it has to be reported,
and wiring that can't work has to stop before the slow nodes run."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from filmcomp import camera, proxy, write

FMT = next(iter(write.FORMATS))


@pytest.fixture
def shot(tmp_path, monkeypatch):
    """A 160x96 film loaded at 80x48, and a function that exports edited frames and returns the report."""
    monkeypatch.setattr(write.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: (str(tmp_path), "out", 1, "", ""))
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=True))
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None))
    monkeypatch.setattr(write.ui, "PreviewText", lambda text: text)
    monkeypatch.setattr(write.io, "NodeOutput", lambda path, ui: ui)
    film = str(tmp_path / "film.mov")
    y, x = np.mgrid[0:96, 0:160]
    frame = np.stack([0.3 + 0.2 * np.sin(x / 9), 0.4 + 0.2 * np.sin(y / 7), 0.3 + 0.1 * np.sin((x + y) / 5)], -1)
    write._write(film, torch.from_numpy(frame.astype(np.float32))[None].repeat(4, 1, 1, 1), "24/1", FMT)

    def load(edge=48, native=True):
        images, _, _, source = proxy._decode(film, edge, True, native)
        return images, source

    def export(images, source, coverage=None, **kwargs):
        return write.WriteVideo.execute(images, 24.0, "out", FMT, False, source=source, coverage=coverage, **kwargs)
    return SimpleNamespace(load=load, export=export)


def _mask(x0, y0, x1, y1, h=48, w=80):
    mask = torch.zeros(1, h, w)
    mask[:, y0:y1, x0:x1] = 1
    return mask


def test_nothing_is_reported_when_the_edit_fits(shot):
    images, source = shot.load()
    assert "missing" not in shot.export(images, source, torch.zeros(1, 48, 80))    # untouched film needs no coverage
    images[:, 12:36, 20:60] += 0.3
    assert "missing" not in shot.export(images, source, _mask(20, 12, 60, 36))


@pytest.mark.parametrize("coverage,share", [(_mask(30, 12, 60, 36), "up to 1"), (torch.zeros(1, 48, 80), "all")])
def test_an_edit_outside_coverage_is_reported(shot, coverage, share):
    images, source = shot.load()
    images[1:3, 12:36, 20:60] += 0.3
    report = shot.export(images, source, coverage)
    assert "\nWARNING: %s" % share in report and "missing from the file in 2 of 4 frames (1-2)" in report


def test_a_monochrome_film_is_compared_in_monochrome(shot):
    images, source = shot.load()
    gray = (images @ torch.tensor([0.2126, 0.7152, 0.0722]))[..., None].repeat(1, 1, 1, 3)
    empty = torch.zeros(1, 48, 80)
    assert "missing" not in shot.export(gray, source, empty, monochrome=True)
    assert "WARNING: all of the edit is missing" in shot.export(gray, source, empty)


def test_coverage_on_a_stabilized_canvas_follows_the_camera(shot):
    images, source = shot.load()
    matrices = [[[1, 0, 8.0 * t], [0, 1, 0], [0, 0, 1]] for t in range(4)]
    track = dict(model=camera.MODELS[2], reference=0, width=80, height=48, matrices=matrices)
    canvas = _mask(40, 12, 60, 36, w=104)
    for t in range(4):     # the same area of the canvas, seen from a moving camera
        images[t, 12:36, 40 - 8 * t:60 - 8 * t] += 0.3
    assert "missing" not in shot.export(images, source, canvas, track=track)
    report = shot.export(images.roll(16, 2), source, canvas, track=track)
    assert "missing from the file in 4 of 4 frames (0-3)" in report


def test_wiring_that_stops_a_larger_clip_is_mentioned_on_a_small_one(shot):
    images, source = shot.load(edge=96)
    assert source.working == source.size
    assert "stops here until coverage is connected." in shot.export(images, source)
    assert "until coverage matches the size of the frames." in shot.export(images, source, torch.ones(1, 48, 80))
    assert "stops here" not in shot.export(images, source, torch.ones(1, 96, 160))
    assert "stops here" not in shot.export(images, None)
    assert "stops here" not in shot.export(*shot.load(edge=96, native=False))


def test_missing_coverage_stops_before_the_images_are_made(shot):
    asks = write.WriteVideo.check_lazy_status
    _, source = shot.load()
    waiting = dict(images=None, fps=24.0)
    with pytest.raises(ValueError, match="connect coverage"):
        asks(source=source, **waiting)
    with pytest.raises(ValueError, match="coverage is 40x24, but the images are 80x48"):
        asks(source=source, coverage=torch.ones(1, 24, 40), **waiting)
    # with a track, the coverage can be on a canvas that only the track knows
    assert asks(source=source, coverage=torch.ones(1, 24, 40), track=None, **waiting) == ["images", "track"]
    assert asks(source=source, coverage=torch.ones(1, 48, 80), **waiting) == ["images"]


def test_only_connected_inputs_that_have_not_run_are_requested(shot):
    asks = write.WriteVideo.check_lazy_status
    assert asks(images=None, fps=24.0) == ["images"]
    assert asks(images=object(), matte=None, track=None) == ["track", "matte"]
    assert asks(images=object(), matte=object()) == []
    (_, small), (_, full) = shot.load(), shot.load(edge=96)
    ready = dict(images=object(), coverage=torch.ones(1, 48, 80), replace_ground=True)
    assert asks(source=small, ground_mask=None, **ready) == ["ground_mask"]
    assert asks(source=small, **ready) == []                         # not connected, so execute explains it
    assert asks(source=full, ground_mask=None, **ready) == []        # not used at the working size


def test_every_lazy_input_is_requested():
    source = inspect.getsource(write.WriteVideo)
    wanted = [line for line in source.split("Input(")[1:] if "lazy=True" in line]
    assert sorted(entry.split('"')[1] for entry in wanted) == ["ground_mask", "images", "matte", "track"]
