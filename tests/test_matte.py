import torch
from hypothesis import given
from hypothesis import strategies as st

from filmcomp.matte import _mask_present


def test_empty_mask_is_not_found():
    found, count, info = _mask_present(torch.zeros(12, 100, 200))
    assert not found
    assert count == 0
    assert "empty" in info


def test_zero_frame_mask_is_not_found():
    found, count, info = _mask_present(torch.zeros(0, 100, 200))
    assert not found
    assert count == 0
    assert "empty" in info


def test_2d_single_mask_works():
    m = torch.zeros(100, 200)
    m[30:60, 80:110] = 1.0
    found, count, info = _mask_present(m, min_size=0.1, min_frames=1)
    assert found
    assert count == 1
    assert "1/1 frame" in info


def test_small_specks_at_opposite_corners_are_rejected():
    m = torch.zeros(5, 200, 400)
    # 3x3 specks at opposite corners have a huge bounding box (400x200) but tiny area (18 px)
    m[:, 0:3, 0:3] = 1.0
    m[:, 197:200, 397:400] = 1.0
    found, count, info = _mask_present(m, min_size=0.05, min_frames=1)
    assert not found
    assert count == 0
    assert "sparse" in info


def test_below_min_size_is_rejected_and_zero_min_size_accepts_one_pixel():
    m = torch.zeros(4, 200, 200)
    m[2, 50:55, 50:55] = 1.0  # 5x5 px = 2.5% of 200
    found, count, info = _mask_present(m, min_size=0.05, min_frames=1)
    assert not found
    assert count == 0
    assert "below" in info

    found0, count0, _ = _mask_present(m, min_size=0.0, min_frames=1)
    assert found0
    assert count0 == 1


def test_min_frames_threshold():
    m = torch.zeros(10, 100, 100)
    m[3:5, 20:40, 20:40] = 1.0  # 2 frames with a 20x20 mask
    found, count, info = _mask_present(m, min_size=0.1, min_frames=3)
    assert not found
    assert count == 2
    assert "need 3" in info

    found2, count2, _ = _mask_present(m, min_size=0.1, min_frames=2)
    assert found2
    assert count2 == 2


def test_threshold_excludes_weak_values():
    m = torch.full((3, 100, 100), 0.4)
    found, count, _ = _mask_present(m, min_size=0.0, threshold=0.5)
    assert not found
    assert count == 0


@given(
    n=st.integers(1, 20),
    h=st.integers(32, 128),
    w=st.integers(32, 128),
    box_side=st.integers(1, 32),
    active_frames=st.integers(0, 20),
    min_size=st.floats(0.0, 0.5),
    min_frames=st.integers(1, 10),
)
def test_solid_square_matches_size_and_frame_thresholds(n, h, w, box_side, active_frames, min_size, min_frames):
    side = min(box_side, h, w)
    active = min(active_frames, n)
    m = torch.zeros(n, h, w)
    if active > 0:
        m[:active, :side, :side] = 1.0
    found, count, info = _mask_present(m, min_size=min_size, min_frames=min_frames)
    short = min(h, w)
    frame_ok = (min_size <= 0.0) or (side >= min_size * short)
    expected_count = active if frame_ok else 0
    assert count == expected_count
    assert found == (expected_count >= min_frames)
    assert isinstance(info, str) and len(info) > 0
