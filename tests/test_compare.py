"""Compare Video preserves corresponding frames and keeps previews out of the output directory."""
from collections import OrderedDict
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from filmcomp import compare
from filmcomp.compare import CompareVideo
from filmcomp.inspect_repair import InspectRepair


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


@pytest.mark.parametrize("swap", [False, True])
def test_smaller_clip_is_upscaled_to_the_larger(render, tmp_path, swap):
    # 832x480 against 2016x1152 at a twentieth of the size: the aspect ratios differ by about 1%.
    small = torch.full((2, 24, 42, 3), 0.6)
    large = torch.rand(2, 58, 101, 3)
    a, b = (large, small) if swap else (small, large)
    meta = render(a, b, mask=torch.ones(24, 42))
    assert (meta["width"], meta["height"], meta["resized"]) == (101, 58, False)
    assert meta["scaled"] == {"clip": "B" if swap else "A", "width": 42, "height": 24}
    left, right, mask = np.split(pair(tmp_path, meta, 0), 3, axis=1)
    np.testing.assert_array_equal(left if swap else right, (large[0] * 255).round().numpy())
    assert ((right if swap else left) == 153).all() and (mask == 255).all()

    halved = render(a, b, max_width=50)
    assert (halved["width"], halved["height"], halved["resized"]) == (50, 29, True)
    assert render(small, small)["scaled"] is None


@pytest.mark.parametrize("start", [4, 50])
def test_a_start_past_the_end_previews_from_the_first_frame(render, tmp_path, start):
    """Examples 10 to 12 start at frame 50. A shorter clip of your own must not fail the run at the last node."""
    clip = torch.rand(4, 8, 12, 3)
    meta = render(clip, clip, start_frame=start, frame_count=3)
    assert (meta["first"], meta["count"], meta["past"]) == (0, 3, start)
    assert meta == {**render(clip, clip, frame_count=3), "subfolder": meta["subfolder"], "past": start}
    assert render(clip, clip, start_frame=3)["past"] is None


def test_reject_misaligned_inputs_before_writing(render, tmp_path):
    clip = torch.rand(4, 8, 12, 3)
    with pytest.raises(ValueError, match="A is 12×8 and B is 12×6.*same aspect ratio"):
        render(clip, clip[:, :6])
    with pytest.raises(ValueError, match="start_frame"):
        render(clip, clip, start_frame=-1)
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


@pytest.fixture(params=[CompareVideo, InspectRepair])
def viewer(request, tmp_path, monkeypatch):
    node = request.param
    monkeypatch.setattr(compare, "_previews", OrderedDict())
    monkeypatch.setattr(node, "hidden", SimpleNamespace(unique_id="5"))
    monkeypatch.setattr(compare.folder_paths, "get_temp_directory", lambda: str(tmp_path))
    monkeypatch.setattr(compare.io, "NodeOutput", lambda *args, ui: ui["filmcomp_compare"][0])
    frames = torch.rand(3, 12, 16, 3)
    inputs = (frames, frames) if node is CompareVideo else (frames[..., 0],)

    def run(**kwargs):
        meta = node.execute(*inputs, **kwargs)
        return tmp_path / meta["subfolder"]

    return node.fingerprint_inputs, run


@pytest.mark.parametrize("key,value", [("frame_count", -3), ("max_width", -1), ("fps", 0), ("fps", float("nan"))])
def test_invalid_linked_controls_do_not_write_a_preview(viewer, tmp_path, key, value):
    _, run = viewer
    with pytest.raises(ValueError, match=key):
        run(**{key: value})
    assert not list(tmp_path.iterdir())


def test_only_replace_a_viewers_own_complete_preview(viewer, monkeypatch):
    fingerprint, run = viewer
    token = fingerprint(comparison="first:0")
    old = run(comparison="first:0")
    other = run(comparison="second:0")
    assert token == fingerprint(comparison="first:0")
    with monkeypatch.context() as patch:
        patch.setattr(cv2, "imencode", lambda *args: (False, None))
        with pytest.raises(RuntimeError, match="encode"):
            run(comparison="first:0")
    assert (old / "2.png").exists() and other.is_dir()
    fresh = run(comparison="first:1")
    assert fresh.is_dir() and other.is_dir() and not old.exists()
    assert fingerprint(comparison="first:1") != token


def test_cached_preview_recovers_after_cleanup_and_control_changes(viewer):
    fingerprint, run = viewer
    initial = fingerprint()
    old = run()
    assert fingerprint() == initial
    (old / "1.png").unlink()
    restored = fingerprint()
    assert restored != initial
    fresh = run()
    assert fingerprint() == restored and not old.exists()
    scaled = fingerprint(max_width=8)
    run(max_width=8)
    assert not fresh.exists() and fingerprint(max_width=8) == scaled
    assert fingerprint() not in (initial, restored, scaled)


def test_least_recently_used_preview_is_retired(viewer, monkeypatch, tmp_path):
    fingerprint, run = viewer
    monkeypatch.setattr(compare, "_MAX_VIEWERS", 2)
    keep = run(comparison="left")
    retired = run(comparison="right")
    fingerprint(comparison="left")
    newest = run(comparison="new")
    assert set(tmp_path.iterdir()) == {keep, newest}
    assert not retired.exists()
