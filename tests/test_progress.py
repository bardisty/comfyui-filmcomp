"""Every slow node moves its progress bar to the end, and stops soon after Cancel without leaving a file behind."""

import os
from threading import Lock
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from filmcomp import camera, composite, crop, detail, matte, ops, plate, proxy, shadow, write

N, H, W = 11, 96, 128


class Cancelled(BaseException):
    """As ComfyUI's own exception, which isn't an Exception."""


@pytest.fixture
def bars(monkeypatch, tmp_path):
    """The bars a run made, as [total, done]. bars.stop_after(k) presses Cancel once k steps were reported."""
    class Bars(list):
        limit = None

        def stop_after(self, steps):
            self.limit = steps

    bars = Bars()

    def bar(total):
        entry = [total, 0]
        bars.append(entry)

        def update(steps):
            entry[1] += steps
        return SimpleNamespace(update=update)

    def check():
        if bars.limit is not None and sum(done for _, done in bars) >= bars.limit:
            raise Cancelled

    monkeypatch.setattr(ops.comfy.utils, "ProgressBar", bar)
    monkeypatch.setattr(ops.comfy.model_management, "throw_exception_if_processing_interrupted", check)
    monkeypatch.setattr(ops.comfy.model_management, "get_torch_device", lambda: "cpu")
    monkeypatch.setattr(ops.comfy.utils, "common_upscale", lambda x, w, h, *_: torch.nn.functional.interpolate(
        x, size=(h, w), mode="bilinear"))
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kwargs: args)
    monkeypatch.setattr(write.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: (str(tmp_path), "shot", 1, "", ""))
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=True))
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None))
    return bars


film = torch.from_numpy(np.random.default_rng(0).uniform(0.1, 0.9, (N, H, W, 3)).astype(np.float32))
render = film.flip(0)
person = torch.zeros(N, H, W)
person[:, 24:72, 40:88] = 1
TRACK = dict(model=camera.MODELS[2], reference=5, width=W, height=H, matrices=[np.eye(3).tolist()] * N)
PADDED = dict(TRACK, matrices=[[[1, 0, 2.0 * (t - 5)], [0, 1, 0], [0, 0, 1]] for t in range(N)])
BOX = '{"w": 64, "h": 64, "xy": %s, "W": %d, "H": %d}' % ([[32, 16]] * N, W, H)


def replace(**kwargs):
    given = dict(grow=2, feather=2, search_radius=16, temporal_radius=1, color_match=True, grain=0)
    return composite.ReplacementComposite.execute(film, render, person, **{**given, **kwargs})


def clean(**kwargs):
    return plate.TemporalCleanPlate.execute(film, person, 2, 2, **kwargs)


def static(**kwargs):
    given = dict(exclude_grow=2, min_frames=1, grow=0, feather=0, percentile=50)
    return plate.CleanStaticArea.execute(**{**given, "frames": film, "mask": torch.ones(1, H, W), **kwargs})


NODES = {
    "Track Camera": lambda: camera.TrackCamera.execute(film, camera.MODELS[0], -1, 2, exclude=person),
    "Track Camera, one mask": lambda: camera.TrackCamera.execute(film, camera.MODELS[0], -1, 2, exclude=person[:1]),
    "Stabilize": lambda: camera.Stabilize.execute(film, TRACK, camera.Stabilize.MASK_MODES[1], True, mask=person),
    "Restore Camera Move": lambda: camera.RestoreCameraMove.execute(film, TRACK, mask=person),
    "Composite to Source Resolution": lambda: camera.CompositeToPlate.execute(film, render, TRACK, person,
                                                                              use_detail=False),
    "Replacement Composite": lambda: replace(generated_mask=person),
    "Replacement Composite, no match": lambda: replace(match_smoothing=0, single_person=False),
    "Replacement Composite, footage": lambda: replace(generated_mask=person, revealed_background="footage",
                                                      reveal_search=2),
    "Detail Composite": lambda: detail.DetailComposite.execute(film, render, person, 0.85, 1.6, 2, 1.0, 0.75),
    "Person Crop": lambda: crop.PersonCrop.execute(film, "full person", 0.25, 256, mask=person, original=render),
    "Person Crop, mask alone": lambda: crop.PersonCrop.execute(film, "full person", 0.25, 256, mask=person,
                                                               single_object=False),
    "Paste Crop": lambda: crop.PasteCrop.execute(film, render, BOX, mask=person),
    "Crop With Box": lambda: crop.CropWithBox.execute(BOX, 0, 64, 64, images=film),
    "Crop With Box, with a mask": lambda: crop.CropWithBox.execute(BOX, 0, 64, 64, images=film, mask=person),
    "Inpaint Crop": lambda: crop.InpaintCrop.execute(film, person, 2, "full person", 0.3, 256, True),
    "Crop a Fixed Box": lambda: crop.FixedBoxCrop.execute(film, 0, 0, 64, 64, 64, 64, mask=person),
    "Detail Strength Mask": lambda: matte.DetailStrengthMask.execute(person, 1.0, 0.35, 0.08, 0.03),
    "Shadow Extract": lambda: shadow.ShadowExtract.execute(film, person, 8, 1.5),
    "Shadow Composite": lambda: shadow.ShadowComposite.execute(film, person * 0.5, 1.0, 1.5),
    "Temporal Clean Plate": clean,
    "Temporal Clean Plate, moving": lambda: clean(camera="moving", search_frames=2),
    "Clean Static Area": lambda: static(exclude=person),
    "Clean Static Area, stabilized": lambda: static(
        track=PADDED, exclude=person, mask=torch.ones(1, H, W),
        frames=camera.Stabilize.execute(film, PADDED, camera.Stabilize.MASK_MODES[0], True)[0]),
    "Preview Video": lambda: write.PreviewVideo.execute(film, 24.0, 64),
    "Write Video": lambda: write.WriteVideo.execute(film, 24.0, "shot", next(iter(write.FORMATS)), True),
}


@pytest.mark.parametrize("name", NODES)
def test_the_bar_moves_and_ends_at_its_total(bars, name):
    NODES[name]()
    assert bars and all(total == done for total, done in bars), list(bars)


def test_a_small_area_cleaned_in_one_go_still_fills_the_bar(bars):
    static()
    assert list(bars) == [[N, N]]


@pytest.mark.parametrize("name", NODES)
def test_cancel_stops_the_node(bars, tmp_path, name):
    bars.stop_after(1)
    with pytest.raises(Cancelled):
        NODES[name]()
    total, done = bars[-1]
    assert done < total or total <= ops.BATCH
    assert not os.listdir(tmp_path)


def test_a_failed_export_keeps_files_that_were_there_before(tmp_path):
    old, new = tmp_path / "old.mov", tmp_path / "new.mov"
    old.write_bytes(b"old")
    with pytest.raises(Cancelled), write._complete_or_removed(str(old), None, str(new)):
        new.write_bytes(b"half")
        raise Cancelled
    assert old.read_bytes() == b"old" and not new.exists()


def test_working_resolution_reports_each_frame_it_reads(bars, tmp_path):
    clip = str(tmp_path / "clip.mov")
    write._write(clip, film, "24/1", next(iter(write.FORMATS)))
    for start, count, total, done in ((0, 0, N, N), (3, 0, N - 3, N - 3), (3, 4, 4, 4), (3, 50, 50, N - 3)):
        bars.clear()
        proxy._decode(clip, 48, True, True, start, count)
        assert list(bars) == [[total, done]]


def test_cancel_drops_the_work_that_has_not_started(bars):
    started = []
    bars.stop_after(1)
    with pytest.raises(Cancelled):
        ops._map_pool(lambda i: started.append(i) or torch.zeros(1).sum(), range(100_000), ops._Progress(100_000))
    assert len(started) < 100_000


@pytest.mark.parametrize("ending", ["cancel", "error"])
def test_no_worker_is_still_running_after_an_early_end(bars, ending):
    """Callers delete their files when a loop ends early. A worker that finishes later would write one again."""
    running, lock = set(), Lock()

    def work(i):
        with lock:
            running.add(i)
        sleep(0.002 if i == 0 else 0.2)
        if i == 0 and ending == "error":
            raise ValueError("broken frame")
        with lock:
            running.remove(i)

    if ending == "cancel":
        bars.stop_after(0)
    with pytest.raises(Cancelled if ending == "cancel" else ValueError):
        ops._map_pool(work, range(64), ops._Progress(64))
    assert running <= {0} and (ending == "error" or not running)
