"""Clean Static Area: a still background comes back from the frames that show it, and pixels no frame shows are left
alone unless they are filled in."""
import numpy as np
import pytest
import torch

from filmcomp import camera, ops, plate

N, H, W = 12, 64, 96
RED = torch.tensor([0.9, 0.1, 0.1])


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.setattr(plate.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(plate.io, "NodeOutput", lambda *args, **kw: args)

    def run(frames, mask, **kw):
        plate.ui.PreviewText.reset_mock()
        settings = dict(exclude_grow=0, min_frames=3, grow=0, feather=0.0, percentile=50)
        out, cleaned = plate.CleanStaticArea.execute(frames, mask=mask, **{**settings, **kw})
        return out, cleaned, plate.ui.PreviewText.call_args.args[0]
    return run


def _background(w=W):
    x = torch.rand(1, 3, H, w, generator=torch.Generator().manual_seed(4))
    return (ops._blur(x, 2.0)[0].movedim(0, -1) * 0.8).clamp(0, 1)


def _shot(step):
    """A red block, 20 px wide, that crosses a still background at `step` px per frame."""
    bg = _background()
    frames, who = bg.repeat(N, 1, 1, 1), torch.zeros(N, H, W)
    for t in range(N):
        who[t, 16:48, 10 + step * t:30 + step * t] = 1
    return bg, torch.where(who[..., None] > 0, RED, frames), who


def _area(y0=8, y1=56, x0=4, x1=92):
    m = torch.zeros(1, H, W)
    m[:, y0:y1, x0:x1] = 1
    return m


def test_what_crosses_the_area_is_removed_in_every_frame(clean):
    bg, frames, _ = _shot(step=6)
    out, cleaned, report = clean(frames, _area())
    inside = _area()[0] > 0
    assert torch.allclose(out[:, inside], bg[inside].expand(N, -1, -1), atol=1e-6)
    assert torch.equal(out[:, ~inside], frames[:, ~inside])
    assert torch.equal(cleaned, _area())
    assert report.startswith("cleaned 100.0% of the area")


def test_exclude_recovers_what_shows_in_only_a_few_frames(clean):
    # At 1 px per frame the block covers its middle in most frames, so a plain median is red there
    bg, frames, who = _shot(step=1)
    often = who.sum(0) == N - 3
    assert often.any()
    out, _, _ = clean(frames, _area())
    assert torch.allclose(out[0][often], RED.expand(int(often.sum()), 3))
    out, _, _ = clean(frames, _area(), exclude=who)
    assert torch.allclose(out[0][often], bg[often], atol=1e-6)


def test_pixels_seen_too_rarely_are_left_alone_or_filled(clean):
    bg, frames, who = _shot(step=1)
    unseen = who.sum(0) > N - 3
    for feather in (0.0, 2.0):
        out, cleaned, report = clean(frames, _area(), exclude=who, feather=feather)
        assert torch.equal(out[:, unseen], frames[:, unseen])
        assert cleaned[0][unseen].max() == 0
        assert "left as it is" in report
    out, cleaned, report = clean(frames, _area(), exclude=who)
    assert cleaned[0][(_area()[0] > 0) & ~unseen].min() == 1
    out, cleaned, report = clean(frames, _area(), exclude=who, fill_unseen=True)
    assert torch.equal(cleaned, _area())
    assert float((out[:, unseen] - bg[unseen]).abs().mean()) < 0.1
    assert "filled from the pixels around it" in report


@pytest.mark.parametrize("grow", [8, 40])        # two ways to grow the mask, small and large
def test_exclude_grow_keeps_the_soft_edge_out(clean, grow):
    # A dark halo, 6 px around the block, that the mask misses
    bg = _background()
    frames, who = bg.repeat(N, 1, 1, 1), torch.zeros(N, H, W)
    for t in range(N):
        x = 10 if t < 8 else 60
        frames[t, 18:46, x - 6:x + 22] = 0
        who[t, 24:40, x:x + 16] = 1
    halo = torch.zeros(H, W, dtype=torch.bool)
    halo[26:38, 5:9] = True
    out, _, _ = clean(frames, _area(), exclude=who)
    assert out[0][halo].max() == 0
    if grow < 32:
        out, _, _ = clean(frames, _area(), exclude=who, exclude_grow=grow)
        assert torch.allclose(out[0][halo], bg[halo], atol=1e-6)
    else:                                       # so far that no frame counts: nothing is touched
        out, cleaned, _ = clean(frames, _area(), exclude=who, exclude_grow=grow, min_frames=5)
        assert cleaned[0][halo].max() == 0 and torch.equal(out[:, halo], frames[:, halo])


def test_an_empty_mask_changes_nothing(clean):
    _, frames, _ = _shot(step=6)
    out, cleaned, report = clean(frames, torch.zeros(1, H, W))
    assert torch.equal(out, frames) and cleaned.max() == 0
    assert "the mask is empty" in report


def test_feather_blends_only_near_the_edge(clean):
    _, frames, _ = _shot(step=6)
    _, cleaned, _ = clean(frames, _area(), feather=2.0)
    assert cleaned[0, 24:40, 20:70].min() > 0.999
    assert 0.3 < float(cleaned[0, 32, 4]) < 0.7
    assert cleaned[0, 32, :1].max() < 0.1


def test_a_shot_sized_mask_moves_with_the_track(clean):
    # The camera pans 2 px per frame. On the stabilized canvas the background holds still, and each frame shows only its
    # own part of it: the rest is a streak of edge pixels, which must not count.
    pan = 2
    world = _background(W + pan * N)
    track = {"width": W, "height": H,
             "matrices": [np.array([[1, 0, pan * t], [0, 1, 0], [0, 0, 1]], float) for t in range(N)]}
    ox, oy, cw, ch = camera._margins(track)
    frames, who = torch.zeros(N, ch, cw, 3), torch.zeros(N, H, W)
    for t in range(N):
        x = ox + pan * t
        frames[t] = 1.0                                             # the streak
        frames[t, oy:oy + H, x:x + W] = world[:, pan * t:pan * t + W]
        who[t, 16:48, 6 * t:6 * t + 20] = 1
        frames[t, oy + 16:oy + 48, x + 6 * t:x + 6 * t + 20] = RED
    out, cleaned, _ = clean(frames, _area(20, 44, 10, 60), track=track, exclude=who, min_frames=1)
    area = cleaned[0] > 0.5
    ys, xs = torch.nonzero(area, as_tuple=True)
    # the area covers the mask's path across the canvas
    assert (int(ys.min()), int(ys.max()), int(xs.min())) == (oy + 20, oy + 43, ox + 10)
    assert int(xs.max()) == ox + 59 + pan * (N - 1)
    want = world[ys - oy, xs - ox]
    assert torch.allclose(out[0][area], want, atol=1e-5)
    assert torch.equal(out[:, ~area], frames[:, ~area])


def test_more_frames_than_the_track_is_refused(clean):
    _, frames, _ = _shot(step=6)
    track = {"width": W, "height": H, "matrices": [np.eye(3)] * (N - 1)}
    with pytest.raises(ValueError, match="12 frames but the track has only 11"):
        clean(frames, _area(), track=track)
