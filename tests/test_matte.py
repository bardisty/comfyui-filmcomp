import sys
import types
from types import SimpleNamespace

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from filmcomp import matte
from filmcomp.matte import _detail_strength_mask, _mask_present, _temporal_gaussian, _temporal_median_binary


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


def test_temporal_median_removes_single_and_two_frame_dropouts_and_spikes():
    # 1-frame dropout at t=4 and 2-frame dropout at t=9..10 inside a 15-frame solid mask
    m = torch.ones(15, 8, 8)
    m[4] = 0.0
    m[9:11] = 0.0
    out3 = _temporal_median_binary(m, 3)
    assert float(out3[4].min()) == 1.0  # 1-frame dropout fixed by 3-frame median
    assert float(out3[9].max()) == 0.0  # 2-frame dropout survives 3-frame median

    out5 = _temporal_median_binary(m, 5)
    assert torch.equal(out5, torch.ones_like(m))  # both 1- and 2-frame dropouts fixed by 5-frame median

    # 1-frame spike at t=6 in an empty mask
    s = torch.zeros(11, 8, 8)
    s[6] = 1.0
    assert float(_temporal_median_binary(s, 3).max()) == 0.0
    assert float(_temporal_median_binary(s, 5).max()) == 0.0


def test_temporal_median_short_clips_and_off():
    m1 = torch.ones(1, 6, 6)
    assert torch.equal(_temporal_median_binary(m1, 5), m1)
    m2 = torch.stack([torch.ones(6, 6), torch.zeros(6, 6)])
    assert torch.equal(_temporal_median_binary(m2, 5), m2)
    m5 = torch.stack([torch.ones(6, 6), torch.zeros(6, 6), torch.ones(6, 6), torch.ones(6, 6), torch.ones(6, 6)])
    assert torch.equal(_temporal_median_binary(m5, 0), m5)
    assert torch.equal(_temporal_median_binary(m5, 1), m5)


def test_detail_strength_mask_temporal_smooth_kills_flicker_and_softens_entry():
    # Mask absent for frames 0..4, present for frames 5..14, with a 1-frame dropout on frame 9
    m = torch.zeros(15, 32, 32)
    m[5:, 10:22, 10:22] = 1.0
    m[9] = 0.0

    raw = _detail_strength_mask(m, 1.0, 1.0, grow=0.0, mouth_grow=0.0, temporal_smooth=0)
    assert float(raw[9, 15, 15]) == 0.0

    sm = _detail_strength_mask(m, 1.0, 1.0, grow=0.0, mouth_grow=0.0, temporal_smooth=5)
    assert float(sm[9, 15, 15]) > 0.99
    # Entry around t=4..5 transitions smoothly rather than snapping 0 -> 1 in one step
    assert 0.0 < float(sm[4, 15, 15]) < float(sm[5, 15, 15]) < 1.0


def test_detail_strength_mask_temporal_smooth_with_mouth_and_eyes_band():
    head = torch.zeros(9, 40, 40)
    head[:, 8:32, 10:30] = 1.0
    head[4] = 0.0  # 1-frame head dropout
    mouth = torch.zeros(9, 40, 40)
    mouth[:, 24:30, 15:25] = 1.0
    mouth[4] = 0.0

    out_m = _detail_strength_mask(head, 1.0, 0.35, grow=0.0, mouth_grow=0.0, mouth=mouth, temporal_smooth=5)
    assert float(out_m[4, 15, 20]) > 0.95  # head restored
    assert abs(float(out_m[4, 27, 20]) - 0.35) < 0.05  # mouth strength preserved

    out_e = _detail_strength_mask(head, 1.0, 0.35, grow=0.0, mouth_grow=0.0, region="eyes band", temporal_smooth=5)
    assert out_e.shape == head.shape
    assert float(out_e[4].max()) > 0.5


@given(
    n=st.integers(1, 16),
    h=st.integers(8, 24),
    w=st.integers(8, 24),
    window=st.integers(0, 9),
    strength=st.floats(0.0, 1.0),
)
def test_temporal_smooth_preserves_shape_and_bounds(n, h, w, window, strength):
    gen = torch.Generator().manual_seed(n * 97 + h * 13 + w * 7 + window)
    m = (torch.rand((n, h, w), generator=gen) > 0.4).float()
    out = _detail_strength_mask(m, strength, strength, grow=0.0, mouth_grow=0.0, temporal_smooth=window)
    assert out.shape == (n, h, w)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= strength + 1e-5
    if window <= 1:
        assert torch.allclose(out, (m > 0.5).float() * strength)


def test_temporal_gaussian_preserves_constant_mask():
    c = torch.full((8, 10, 10), 0.7)
    out = _temporal_gaussian(c, 1.0)
    assert torch.allclose(out, c, atol=1e-5)


@pytest.fixture
def nodes(monkeypatch):
    """The nodes themselves, with SAM 3's bit-packed masks as ComfyUI's comfy.ldm.sam3.tracker unpacks them."""
    monkeypatch.setattr(matte.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(matte.io, "NodeOutput", lambda *args, **kw: args)
    tracker = types.ModuleType("comfy.ldm.sam3.tracker")
    tracker.unpack_masks = lambda packed: (packed.unsqueeze(-1) & (1 << torch.arange(8)).byte()).bool().flatten(-2)
    for name in ("comfy.ldm", "comfy.ldm.sam3"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "comfy.ldm.sam3.tracker", tracker)
    matte.ui.PreviewText.reset_mock()
    return SimpleNamespace(report=lambda: matte.ui.PreviewText.call_args.args[0])


def _track(*objects, size=(64, 128)):
    """SAM 3 track data: [frames, objects, H, W / 8], one bit per pixel, lowest bit first."""
    masks = torch.stack(objects, 1)
    packed = (masks.unflatten(-1, (-1, 8)) * (1 << torch.arange(8))).sum(-1).byte()
    return {"packed_masks": packed, "orig_size": size, "n_frames": len(masks)}


def _box(x0, x1, n=3, h=32, w=64):
    m = torch.zeros(n, h, w)
    m[:, 8:24, x0:x1] = 1
    return m


def test_pick_tracked_person_takes_the_object_that_overlaps_most(nodes):
    left, middle, right = _box(4, 12), _box(20, 32), _box(40, 52)
    reference = torch.zeros(1, 64, 128)                     # one full-size mask for every frame
    reference[:, 16:48, 44:70] = 1
    mask, others = matte.PickTrackedPerson.execute(_track(left, middle, right), reference, grow_reference=0)

    def full(m):
        return torch.nn.functional.interpolate(m[:, None], size=(64, 128), mode="bilinear")[:, 0]

    assert torch.equal(mask, full(middle)) and torch.equal(others, full(torch.maximum(left, right)))
    assert nodes.report() == "3 objects tracked; picked #1 (100% of the overlap with the reference)"


def test_pick_tracked_person_grows_the_reference_to_reach_a_shifted_person(nodes):
    reference = torch.zeros(3, 64, 128)
    reference[:, 16:48, 44:60] = 1                          # the tracked person starts 20 px to the right of it
    track = _track(_box(40, 52))
    with pytest.raises(ValueError, match="none of the 1 tracked objects touches the reference mask, so"):
        matte.PickTrackedPerson.execute(track, reference, grow_reference=16)
    mask, others = matte.PickTrackedPerson.execute(track, reference, grow_reference=24)
    assert mask[:, 32, 90].min() == 1 and others.max() == 0


def test_pick_tracked_person_says_when_there_is_nothing_to_pick(nodes):
    with pytest.raises(ValueError, match=r"touches the reference mask \(it is empty\)"):
        matte.PickTrackedPerson.execute(_track(_box(4, 12)), torch.zeros(3, 64, 128))
    mask, others = matte.PickTrackedPerson.execute({"packed_masks": None, "orig_size": (64, 128), "n_frames": 3},
                                                   torch.ones(3, 64, 128))
    assert mask.shape == others.shape == (3, 64, 128) and mask.max() == others.max() == 0
    assert nodes.report() == "no objects tracked"


def test_detail_strength_mask_gives_head_and_mouth_their_own_strength(nodes):
    head, mouth = torch.zeros(2, 100, 100), torch.zeros(1, 50, 50)      # one half-size mouth mask for both frames
    head[:, 20:80, 30:70] = 1
    mouth[:, 30:34, 22:28] = 1                              # 60:68, 44:56 at full size
    out, = matte.DetailStrengthMask.execute(head, 0.9, 0.35, 0.0, 0.0, mouth=mouth)
    want = head * 0.9
    want[:, 60:68, 44:56] = 0.35
    assert torch.allclose(out, want)
    grown, = matte.DetailStrengthMask.execute(head, 0.9, 0.35, 0.05, 0.02, mouth=mouth)
    assert torch.allclose(grown[:, 50, [24, 25, 74, 75]], torch.tensor([0, 0.9, 0.9, 0]))       # 5 px
    assert torch.allclose(grown[:, 64, [41, 42, 57, 58]], torch.tensor([0.9, 0.35, 0.35, 0.9]))  # 2 px


@pytest.mark.parametrize("min_frames, found", [(2, True), (3, False)])
def test_mask_present_outputs_the_answer_the_count_and_the_report(nodes, min_frames, found):
    mask = torch.zeros(4, 100, 100)
    mask[1:3, 20:60, 20:50] = 1
    assert matte.MaskPresent.execute(mask, min_frames=min_frames) == (found, 2)
    assert nodes.report().startswith("found in 2/4 frames (median 30x40 px" if found else "not found: met min_size in 2/4")
