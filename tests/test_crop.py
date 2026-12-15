import pytest
import torch
from hypothesis import assume, given
from hypothesis import strategies as st

from filmcomp.crop import FOCUS, _canvas_for, _crop_boxes, _grid_length, _void_length

short_edges = st.integers(256 // 32, 1536 // 32).map(lambda k: k * 32)  # the widget range, step 32
sides = st.floats(16, 4096)


@given(st.integers(0, 2000))
def test_grid_length_is_the_next_h3_frame_count(n):
    g = _grid_length(n)
    assert g >= max(n, 5)
    assert g % 17 == 5
    assert g - 17 < max(n, 5)


@given(st.integers(0, 2000))
def test_void_length_is_the_next_8j_minus_3(n):
    v = _void_length(n)
    assert v >= max(n, 5)
    assert (v + 3) % 8 == 0
    assert v - 8 < max(n, 5)


@given(sides, sides, short_edges)
def test_canvas_sides_are_multiples_of_32_and_keep_orientation(w, h, short_edge):
    cw, ch = _canvas_for(w, h, short_edge)
    assert cw % 32 == 0 and ch % 32 == 0
    assert cw >= 32 and ch >= 32
    assert min(cw, ch) <= short_edge
    if w > h:
        assert cw >= ch
    elif h > w:
        assert ch >= cw


@given(sides, sides, short_edges)
def test_canvas_keeps_the_box_aspect(w, h, short_edge):
    assume(1 / 4 <= w / h <= 4)  # beyond this the 32 px floor on the short side dominates
    cw, ch = _canvas_for(w, h, short_edge)
    # Allow for grid rounding on both axes, including adjustments at the area cap.
    assert abs((cw / ch) / (w / h) - 1) <= 40 / min(cw, ch)


@pytest.mark.parametrize("w,h,short_edge,expected", [
    (1667, 705, 768, (1504, 640)),  # formerly 1568 x 672, over budget
    (705, 1667, 768, (640, 1504)),
    (16, 28, 288, (256, 448)),  # exact aspect one grid step down
    (4096, 16, 256, (3584, 32)),  # the minimum height still counts against the cap
    (1344, 768, 768, (1344, 768)),  # already at the cap
    (4, 3, 768, (1024, 768)),
])
def test_canvas_grid_sizes(w, h, short_edge, expected):
    assert _canvas_for(w, h, short_edge) == expected


@given(sides, sides, short_edges)
def test_canvas_area_stays_under_the_cap(w, h, short_edge):
    cw, ch = _canvas_for(w, h, short_edge)
    assert cw * ch <= short_edge * short_edge * 1344 / 768


@st.composite
def shots(draw):
    """A small mask shot: one rectangle per frame (wandering a little), some frames empty, at least one not."""
    n = draw(st.integers(1, 10))
    H, W = draw(st.integers(24, 160)), draw(st.integers(24, 160))
    m = torch.zeros(n, H, W)
    w0, h0 = draw(st.integers(1, W)), draw(st.integers(1, H))
    present = draw(st.lists(st.booleans(), min_size=n, max_size=n).filter(any))
    for t in range(n):
        if not present[t]:
            continue
        w = max(1, min(W, w0 + draw(st.integers(-8, 8))))
        h = max(1, min(H, h0 + draw(st.integers(-8, 8))))
        x, y = draw(st.integers(0, W - w)), draw(st.integers(0, H - h))
        m[t, y:y + h, x:x + w] = 1
    return m


crop_args = dict(m=shots(), focus=st.sampled_from(sorted(FOCUS)), margin=st.floats(0, 0.5),
                 short_edge=short_edges, follow=st.booleans())


@given(**crop_args)
def test_crop_box_stays_in_the_frame_at_one_size(m, focus, margin, short_edge, follow):
    n, H, W = m.shape
    bw, bh, cw, ch, xy, boxes = _crop_boxes(m, focus, margin, short_edge, follow)
    assert 1 <= bw <= W and 1 <= bh <= H
    assert len(xy) == len(boxes) == n
    for x, y in xy:
        assert 0 <= x <= W - bw
        assert 0 <= y <= H - bh
    assert (cw, ch) == _canvas_for(bw, bh, short_edge)


@given(**crop_args)
def test_crop_box_holds_the_tracked_object_when_it_fits(m, focus, margin, short_edge, follow):
    _, H, W = m.shape
    bw, bh, _, _, xy, boxes = _crop_boxes(m, focus, margin, short_edge, follow)
    for (x, y), (ox0, ox1, oy0, oy1) in zip(xy, boxes):
        # the focused box can reach past the frame (it is at least 16 px tall); what has to stay inside is its
        # part in the frame
        oy1 = min(oy1, H)
        if ox1 - ox0 <= bw:
            assert x <= ox0 and ox1 <= x + bw
        if oy1 - oy0 <= bh:
            assert y <= oy0 and oy1 <= y + bh


@given(**{k: v for k, v in crop_args.items() if k != "follow"})
def test_fixed_crop_box_does_not_move(m, focus, margin, short_edge):
    _, _, _, _, xy, _ = _crop_boxes(m, focus, margin, short_edge, follow=False)
    assert len(set(xy)) == 1


@st.composite
def roomy_shots(draw):
    """A mask shot where the focused box stays >= 32 px and well inside the frame, so aspect isn't clamped."""
    n = draw(st.integers(1, 8))
    H, W = draw(st.integers(240, 360)), draw(st.integers(240, 360))
    m = torch.zeros(n, H, W)
    w0, h0 = draw(st.integers(100, 140)), draw(st.integers(100, 140))
    x0, y0 = draw(st.integers(20, W - w0 - 20)), draw(st.integers(20, H - h0 - 20))
    present = draw(st.lists(st.booleans(), min_size=n, max_size=n).filter(any))
    for t in range(n):
        if not present[t]:
            continue
        w = max(100, min(W - 40, w0 + draw(st.integers(-8, 8))))
        h = max(100, min(H - 40, h0 + draw(st.integers(-8, 8))))
        x = max(0, min(W - w, x0 + draw(st.integers(-8, 8))))
        y = max(0, min(H - h, y0 + draw(st.integers(-8, 8))))
        m[t, y:y + h, x:x + w] = 1
    return m


@given(m=roomy_shots(), focus=st.sampled_from(sorted(FOCUS)), margin=st.floats(0, 0.3),
       short_edge=short_edges, follow=st.booleans())
def test_crop_box_follows_the_canvas_aspect(m, focus, margin, short_edge, follow):
    _, H, W = m.shape
    bw, bh, cw, ch, _, _ = _crop_boxes(m, focus, margin, short_edge, follow)
    assume(bw < W and bh < H)  # a box clamped to the frame can't keep the aspect
    assume(min(bw, bh) >= 32)  # a few px of rounding on a tiny box is a large ratio error
    assert abs((bw / bh) / (cw / ch) - 1) <= 2 / min(bw, bh) + 40 / min(cw, ch)


def test_empty_mask_is_a_readable_error():
    with pytest.raises(ValueError, match="empty"):
        _crop_boxes(torch.zeros(3, 32, 32), "full person", 0.1, 768, True)
