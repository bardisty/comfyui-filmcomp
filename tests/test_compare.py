"""Compare Video preserves corresponding frames and keeps previews out of the output directory."""
import cv2
import numpy as np
import pytest
import torch

from filmcomp import compare
from filmcomp.compare import CompareVideo


@pytest.fixture
def render(tmp_path, monkeypatch):
    monkeypatch.setattr(compare.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(compare.io, "NodeOutput", lambda ui: ui["filmcomp_compare"][0])
    return CompareVideo.execute


def pair(tmp_path, meta, i):
    data = (tmp_path / meta["subfolder"] / f"{i}.png").read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def test_matching_frames_and_masks_keep_native_pixels(render, tmp_path):
    a = torch.rand(6, 9, 13, 4)
    b = torch.rand(4, 9, 13, 3)
    mask = torch.arange(4)[:, None, None].expand(4, 5, 7) / 3
    meta = render(a, b, start_frame=2, frame_count=10, fps=23.976, mask=mask)
    assert (meta["first"], meta["count"], meta["framesA"], meta["framesB"]) == (2, 2, 6, 4)
    assert meta["fps"] == 23.976 and meta["mask"] and not meta["resized"]
    for i in range(2):
        image = pair(tmp_path, meta, i)
        assert image.shape == (9, 39, 3)
        for tile, clip in enumerate([a, b]):
            expected = (clip[i + 2, ..., :3] * 255).round().numpy()
            np.testing.assert_array_equal(image[:, tile * 13:(tile + 1) * 13], expected)
        assert (image[:, 26:] == 85 * (i + 2)).all()


@pytest.mark.parametrize("swap", [False, True])
def test_still_holds_and_limits_apply_to_both_images(render, tmp_path, swap):
    still = torch.full((1, 8, 12, 1), 0.5)
    moving = torch.arange(5)[:, None, None, None].expand(5, 8, 12, 3) / 5
    a, b = (moving, still) if swap else (still, moving)
    meta = render(a, b, start_frame=1, frame_count=2, max_width=6, mask=torch.ones(8, 12))
    assert (meta["width"], meta["height"], meta["count"], meta["resized"]) == (6, 4, 2, True)
    for i in range(2):
        left, right, mask = np.split(pair(tmp_path, meta, i), 3, axis=1)
        assert ((right if swap else left) == 128).all()
        assert ((left if swap else right) == 51 * (i + 1)).all()
        assert (mask == 255).all()


def test_default_range_and_unique_runs(render, tmp_path):
    clip = torch.rand(3, 4, 8, 3)
    one = render(clip, clip, max_width=16)
    two = render(clip, clip, start_frame=2)
    assert one["count"] == 3 and two["count"] == 1 and one["subfolder"] != two["subfolder"]
    assert pair(tmp_path, one, 0).shape == (4, 16, 3)


def test_reject_misaligned_inputs_before_writing(render, tmp_path):
    clip = torch.rand(4, 8, 12, 3)
    with pytest.raises(ValueError, match="same size"):
        render(clip, clip[:, :6])
    with pytest.raises(ValueError, match="start_frame"):
        render(clip, clip, start_frame=4)
    with pytest.raises(ValueError, match="mask has 2 frames"):
        render(clip, clip, mask=torch.ones(2, 8, 12), start_frame=2)
    assert not list(tmp_path.iterdir())


def test_disabled_skips_lazy_branches(render, tmp_path):
    assert CompareVideo.check_lazy_status(a=None, b=None, mask=None) == ["a", "b", "mask"]
    assert CompareVideo.check_lazy_status(a=None, b=None, enabled=False) == []
    assert render(None, None, enabled=False) is None
    assert not list(tmp_path.iterdir())


def test_partial_run_is_removed_on_error(render, tmp_path, monkeypatch):
    clip = torch.rand(1, 4, 8, 3)
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(RuntimeError, match="encode"):
        render(clip, clip)
    assert not list(tmp_path.iterdir())
