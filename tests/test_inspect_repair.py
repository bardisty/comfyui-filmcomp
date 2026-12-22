"""The inspector measures the supplied pixels and writes only temporary viewer tiles."""
import cv2
import numpy as np
import pytest
import torch

from filmcomp import compare
from filmcomp.inspect_repair import InspectRepair


@pytest.fixture
def inspect(tmp_path, monkeypatch):
    monkeypatch.setattr(compare.folder_paths, "get_temp_directory", lambda: str(tmp_path))

    def result(report, ui):
        assert ui["text"] == (report,)
        return ui["filmcomp_compare"][0], report

    monkeypatch.setattr(compare.io, "NodeOutput", result)
    return InspectRepair.execute


def tiles(tmp_path, meta, index=0):
    data = (tmp_path / meta["subfolder"] / f"{index}.png").read_bytes()
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    return np.split(rgb, rgb.shape[1] // meta["width"], axis=1)


def test_mask_only_preserves_soft_values_and_reports_empty_and_abrupt_area_changes(inspect, tmp_path):
    mask = torch.zeros(7, 8, 10)
    mask[1:3, 2:4, 3:5] = 0.5
    mask[3, 1:5, 1:5] = 1
    mask[4, 2:4, 3:5] = 0.75
    mask[5:] = 0.01
    meta, report = inspect(mask, start_frame=1, frame_count=10)
    rows = meta["inspection"]["stats"]
    assert meta["count"] == 6 and meta["first"] == 1
    assert [row["area"] for row in rows] == [4, 4, 16, 4, 0, 0]
    assert [row["jump"] for row in rows] == [False, False, True, True, False, False]
    assert "Empty mask on frames 5–6" in report and "below half on frames 3–4" in report
    assert "4 flagged" in report and "RGB" not in report
    (data,) = tiles(tmp_path, meta)
    assert np.array_equal(data[..., 0], (mask[1].numpy() * 255).round())
    assert not data[..., 1:].any()


def test_change_threshold_checks_all_rgb_channels_and_ignores_alpha(inspect, tmp_path):
    original = torch.zeros(1, 8, 10, 4)
    repaired = original.expand(4, -1, -1, -1).clone()
    repaired[..., 3] = 1
    repaired[:, 3, 2, 0] = 1
    repaired[1, 1, 5, 1] = 2 / 255
    repaired[2, 1, 5, 2] = 2.1 / 255
    mask = torch.zeros(8, 10)
    mask[3, 2] = 1
    saved = repaired.clone()
    meta, report = inspect(mask, original, repaired, start_frame=1, frame_count=2, fps=23.976)
    rows = meta["inspection"]["stats"]
    assert "Changes outside the mask on frame 2." in report and "Connect coverage" in report
    assert [r["outside"] for r in rows] == [0, 1]
    assert rows[1]["box"] == [0.5, 0.125, 0.1, 0.125]
    assert meta["fps"] == 23.976 and meta["width"] == 10
    a, b, data = tiles(tmp_path, meta, 1)
    assert not a.any() and b[1, 5, 2] == 2 and data[1, 5, 2] == 170
    assert torch.equal(repaired, saved)
    _, report = inspect(mask, original, repaired, change_threshold=3)
    assert "No frames flagged" in report


def test_coverage_checks_both_the_matte_and_changes_without_double_counting(inspect, tmp_path):
    mask = torch.zeros(2, 6, 8)
    mask[:, 1:4, 1:4] = 0.25
    coverage = mask[0].clone()
    coverage[2, 2] = 0
    original = torch.zeros(2, 6, 8, 3)
    repair = original.clone()
    repair[1, 2, 2] = 1
    repair[1, 4, 5] = 1
    meta, report = inspect(mask, original, repair, coverage=coverage)
    assert "Outside coverage on frames 0–1" in report
    assert [r["outside"] for r in meta["inspection"]["stats"]] == [1, 2]
    _, _, data = tiles(tmp_path, meta, 1)
    assert data[1, 1].tolist() == [64, 64, 0]
    assert data[2, 2].tolist() == [64, 0, 170]
    _, report = inspect(mask, original, repair, coverage=torch.ones_like(coverage))
    assert "No frames flagged" in report
    _, report = inspect(mask, coverage=coverage)
    assert "Outside coverage" in report and "RGB" not in report


def test_valid_includes_partial_recovery_and_keeps_tiny_flags_when_scaled(inspect, tmp_path):
    mask = torch.ones(1, 16, 24)
    coverage = mask.clone()
    coverage[0, 1, 1] = 0
    valid = mask.repeat(3, 1, 1)
    valid[1, 0, 0] = 0
    valid[1, 1, 1] = 0.98
    valid[1, 1, 7] = 0.99
    valid[1, 10, 20] = 0.2
    meta, report = inspect(mask, coverage=coverage, valid=valid, max_width=3)
    rows = meta["inspection"]["stats"]
    assert "partial clean plate on frame 1" in report
    assert [r["gaps"] for r in rows] == [0, 3, 0]
    assert rows[1]["area"] == 16 * 24 and rows[1]["coverage"] == 16 * 24 - 1
    assert meta["resized"] and meta["inspection"]["pixels"] == 16 * 24
    (data,) = tiles(tmp_path, meta, 1)
    assert data[..., 2].tolist() == [[255, 0, 0], [0, 0, 85]]


@pytest.mark.parametrize("key", ["original", "repaired"])
def test_single_backdrop_and_longer_masks(inspect, tmp_path, key):
    clip = torch.ones(2, 6, 8, 1) * 0.25
    meta, report = inspect(torch.ones(5, 6, 8), **{key: clip})
    assert meta["count"] == 2 and "No frames flagged" in report
    image, _ = tiles(tmp_path, meta)
    assert (image == 64).all()


def test_a_start_past_the_end_checks_from_the_first_frame(inspect, tmp_path):
    mask = torch.ones(3, 8, 12)
    mask[1] = 0
    meta, report = inspect(mask, start_frame=36, frame_count=2)
    assert (meta["first"], meta["count"], meta["past"]) == (0, 2, 36)
    assert report.startswith("start_frame 36 is past the end, so this starts at frame 0.\n") and "frame 1." in report
    assert "past" not in inspect(mask, start_frame=2)[1]


def test_validation_before_creating_a_preview(inspect, tmp_path):
    mask = torch.ones(3, 8, 12)
    with pytest.raises(ValueError, match="same size"):
        inspect(mask, coverage=mask[:, :, :-1])
    with pytest.raises(ValueError, match="valid has 2"):
        inspect(mask, valid=mask[:2])
    with pytest.raises(ValueError, match="mask has 3"):
        inspect(mask, repaired=torch.zeros(4, 8, 12, 3))
    with pytest.raises(ValueError, match="start_frame"):
        inspect(mask, start_frame=-1)
    with pytest.raises(ValueError, match="nonempty"):
        inspect(mask[:0])
    with pytest.raises(ValueError, match="RGB"):
        inspect(mask, original=torch.ones(3, 8, 12, 2))
    assert not list(tmp_path.iterdir())


def test_disabled_or_cancelled_inspection_leaves_no_files(inspect, tmp_path, monkeypatch):
    assert InspectRepair.check_lazy_status(enabled=False, mask=None, repaired=None) == []
    assert InspectRepair.check_lazy_status(mask=None, coverage=None, valid=None) == ["mask", "coverage", "valid"]
    assert inspect(None, enabled=False)[0] is None
    cancelled = False

    def interrupt():
        nonlocal cancelled
        if cancelled:
            raise InterruptedError
        cancelled = True

    monkeypatch.setattr(compare.comfy.model_management, "throw_exception_if_processing_interrupted", interrupt)
    with pytest.raises(InterruptedError):
        inspect(torch.ones(6, 8, 8))
    assert not list(tmp_path.iterdir())
