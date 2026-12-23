"""Temporal Clean Plate's report: fully, partly and not recovered shares of the removed area (#51)."""
import re

import pytest
import torch
import torch.nn.functional as F

from filmcomp import ops, plate

RED = torch.tensor([0.9, 0.1, 0.1])


def _shot(pan, drift, n=10, h=64, w=96):
    """A textured background panned `pan` px/frame, with a red block drifting `drift` px/frame through the scene.
    With drift close to pan, its middle is never uncovered and its edges only in some frames."""
    g = torch.Generator().manual_seed(51)
    world = torch.rand(1, 3, h, w + pan * n, generator=g)
    world = F.avg_pool2d(F.pad(world, (2, 2, 2, 2), mode="reflect"), 5, 1)[0].movedim(0, -1) * 0.7 + 0.15
    frames = torch.stack([world[:, pan * t:pan * t + w] for t in range(n)]).contiguous()
    rm = torch.zeros(n, h, w)
    for t in range(n):
        x0 = 24 + (drift - pan) * t
        rm[t, 18:46, x0:x0 + 30] = 1
        frames[t, 18:46, x0:x0 + 30] = RED
    return frames, rm


def _run(monkeypatch, frames, rm, **kw):
    monkeypatch.setattr(plate.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(plate.io, "NodeOutput", lambda *args, **kwargs: args)
    seen = {}
    moving = plate._moving_clean_plate

    def capture(original, need, busy, *a):
        seen.update(need=need.clone(), busy=busy.clone())
        return moving(original, need, busy, *a)

    monkeypatch.setattr(plate, "_moving_clean_plate", capture)
    plate.ui.PreviewText.reset_mock()
    out, valid, cleanup, gaps = plate.TemporalCleanPlate.execute(frames, rm, 4, 3, seed=5, **kw)
    return out, valid, cleanup, plate.ui.PreviewText.call_args.args[0], seen


def _shares(report):
    return [float(x) for x in re.findall(r"([\d.]+)%", report)]


def _reference(frames, need, busy, search_frames, k, seed):
    """The moving-camera plate as composed before the report fix, straight from _moving_fill."""
    n, h, w = need.shape
    dev = torch.device("cpu")
    flows = ops._background_flows(frames, busy, n, h, w, dev)
    gen_g = torch.Generator(device=dev).manual_seed(seed)
    out, valid = frames[..., :3].clone(), torch.ones((n, h, w))
    for t in range(n):
        res = ops._moving_fill(frames, busy, flows, t, need[t], n, search_frames, k, gen_g, dev)
        if res is None:
            continue
        y0, y1, x0, x1, fill, wgt = res
        crop = out[t, y0:y1, x0:x1]
        out[t, y0:y1, x0:x1] = crop * (1 - wgt[..., None]) + fill.movedim(0, -1) * wgt[..., None]
        valid[t, y0:y1, x0:x1] = torch.where(need[t, y0:y1, x0:x1], wgt, torch.ones_like(wgt))
    return out, valid, valid * need


def test_moving_fills_a_box_shaped_mask_with_the_films_background_and_grain(monkeypatch):
    # A box fills its own bounding rectangle, so the only background around it is what the fill looks for past its edge
    n, h, w = 8, 256, 512
    g = torch.Generator().manual_seed(7)
    picture = ops._blur(torch.rand(1, 3, h, w, generator=g), 8.0)
    picture = (0.45 + 0.12 * (picture - picture.mean()) / picture.std())[0].movedim(0, -1).clamp(0.1, 0.9)
    film = picture + 0.02 * torch.randn(n, h, w, 3, generator=g)
    box = torch.zeros(n, h, w)
    for t in range(n):
        box[t, 60:200, 40 * t:40 * t + 200] = 1
    out, valid, _, report, seen = _run(monkeypatch, torch.where(box[..., None] > 0, RED, film), box, camera="moving")
    filled = seen["need"] & (valid > 0.99)
    assert int(filled.sum()) > 0.9 * int(seen["need"].sum())
    assert _shares(report)[0] > 90
    assert float((out - picture)[filled].abs().mean()) < 0.02        # the grain alone is 0.016
    grain = [float((x - ops._blur(x.movedim(-1, 1), 1.2).movedim(1, -1))[filled].std()) for x in (out, film)]
    assert grain[0] == pytest.approx(grain[1], rel=0.2)


def test_moving_report_splits_partial_fills_and_pixels_are_unchanged(monkeypatch):
    frames, rm = _shot(pan=3, drift=6)
    out, valid, cleanup, report, seen = _run(monkeypatch, frames, rm, camera="moving", search_frames=24)
    need = seen["need"]
    ref = _reference(frames, need, seen["busy"], 24, 3, 5)
    assert torch.equal(out, ref[0]) and torch.equal(valid, ref[1]) and torch.equal(cleanup, ref[2])
    assert bool((valid[~need] == 1).all())

    v = valid[need]
    full, part, none = _shares(report)
    assert full == pytest.approx(100.0 * float((v >= plate.FULL).float().mean()), abs=0.05)
    assert part == pytest.approx(100.0 * float(((v > 0) & (v < plate.FULL)).float().mean()), abs=0.05)
    assert none == pytest.approx(100.0 * float((v == 0).float().mean()), abs=0.05)
    assert min(full, part, none) > 1   # the case has all three


def test_locked_off_report_has_no_partial_share(monkeypatch):
    frames, rm = _shot(pan=0, drift=2)
    out, valid, cleanup, report, _ = _run(monkeypatch, frames, rm, camera="locked off")
    assert bool(((valid == 0) | (valid == 1)).all())   # locked off replaces a pixel fully or not at all
    need = (cleanup > 0) | (valid == 0)                  # no feather: cleanup is 1 exactly where need was filled
    full, rest = _shares(report)[:2]
    assert full == pytest.approx(100.0 * float(cleanup.sum() / need.sum()), abs=0.05)
    assert full + rest == pytest.approx(100.0, abs=0.15)
    assert min(full, rest) > 1
