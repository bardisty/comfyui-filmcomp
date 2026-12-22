"""Replacement Composite on a shot with a known answer: the film shows a red person, the render shows a blue one standing
a little to the side, with the same background in slightly different color. The right result is the film with the blue
person in the film's color, and no red."""
import pytest
import torch
import torch.nn.functional as F

from filmcomp import composite, ops

N, H, W = 6, 160, 240
RED, BLUE = torch.tensor([0.75, 0.15, 0.15]), torch.tensor([0.15, 0.25, 0.70])
GREEN, YELLOW = torch.tensor([0.15, 0.65, 0.20]), torch.tensor([0.80, 0.80, 0.10])


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setattr(composite.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(composite.comfy.model_management, "get_free_memory", lambda *a: 4 << 30)
    monkeypatch.setattr(composite.comfy.utils, "common_upscale",
                        lambda x, w, h, method, crop: F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False))
    monkeypatch.setattr(composite.io, "NodeOutput", lambda *args, **kw: args)


def _block(x0, x1, y0=50, y1=120, n=N, step=3):
    """A rectangle that moves `step` px to the right per frame."""
    m = torch.zeros(n, H, W)
    for t in range(n):
        m[t, y0:y1, x0 + step * t:x1 + step * t] = 1
    return m


def _put(frames, mask, color):
    return torch.where(mask[..., None] > 0.5, color, frames)


def _texture(seed, w=W):
    x = ops._blur(torch.rand(1, 3, H, w, generator=torch.Generator().manual_seed(seed)), 3.0)
    return ((x - x.mean()) / x.std() * 0.05 + 0.42).clamp(0, 1)[0].movedim(0, -1)


def _render(frames):
    """The render's colors: lifted and a little warm."""
    return frames * torch.tensor([0.85, 0.90, 1.0]) + torch.tensor([0.10, 0.06, 0.02])


def _inside(mask, px):
    return 1 - ops._dilate(1 - mask, px) > 0.5


def _red(x):
    return x[..., 0] - x[..., 1:].amax(-1)


BG = _texture(1).expand(N, -1, -1, -1)
OLD, NEW = _block(90, 126), _block(80, 114, y0=44)
FILM, RENDER = _put(BG, OLD, RED), _render(_put(BG, NEW, BLUE))
PERSON = _inside(NEW, 8)
REVEALED = _inside(OLD, 3) & (ops._dilate(NEW, 6) < 0.5)     # the old person stood here, the new one doesn't


def _run(original, generated, original_mask, generated_mask=None, **kw):
    settings = dict(grow=12, feather=10, search_radius=160, temporal_radius=1, color_match=True, grain=0.0)
    composite.ui.PreviewText.reset_mock()
    out, mask = composite.ReplacementComposite.execute(original, generated, original_mask,
                                                       generated_mask=generated_mask, **{**settings, **kw})
    return out, mask, composite.ui.PreviewText.call_args.args[0]


@pytest.mark.parametrize("kw", [{}, dict(match_smoothing=0), dict(edge="grow and feather"), dict(matte="whole shot"),
                                dict(matte="full frame"), dict(clean_plate=BG)],
                         ids=["defaults", "no smoothing", "grow and feather", "whole shot", "full frame", "clean plate"])
def test_the_new_person_takes_the_films_color_and_the_old_one_is_gone(kw):
    out, mask, _ = _run(FILM, RENDER, OLD, NEW, **kw)
    assert torch.equal(out[mask == 0], FILM[mask == 0])
    assert torch.allclose(out[PERSON], BLUE.expand_as(out[PERSON]), atol=0.01)
    assert torch.allclose(out[REVEALED], BG[REVEALED], atol=0.01)
    assert _red(out).max() < _red(BG).max() + 0.01
    assert bool((mask == 1).all()) == (kw.get("matte") == "full frame")


def test_without_matching_the_renders_color_stays():
    out, _, _ = _run(FILM, RENDER, OLD, NEW, color_match=False, local_match=0, detail_match=False)
    assert torch.allclose(out[PERSON], _render(BLUE).expand_as(out[PERSON]), atol=0.01)


def test_whole_shot_uses_one_mask_for_every_frame():
    _, mask, _ = _run(FILM, RENDER, OLD, NEW, matte="whole shot")
    assert torch.equal(mask, mask[:1].expand_as(mask))


def test_a_smaller_render_and_its_mask_are_resized_to_the_film():
    small = F.interpolate(RENDER.movedim(-1, 1), scale_factor=0.5, mode="area").movedim(1, -1)
    out, mask, _ = _run(FILM, small, OLD, F.interpolate(NEW[:, None], scale_factor=0.5)[:, 0])
    assert out.shape == FILM.shape
    assert torch.equal(out[mask == 0], FILM[mask == 0])
    assert torch.allclose(out[_inside(NEW, 12)], BLUE.expand(int(_inside(NEW, 12).sum()), 3), atol=0.01)


def test_a_shorter_render_sets_the_length_and_warns():
    out, mask, report = _run(FILM, RENDER[:4], OLD, NEW)
    assert len(out) == len(mask) == 4
    assert report.startswith("WARNING: original has 6 frames and generated 4")


def test_the_clean_plate_shows_where_it_is_valid_and_the_render_elsewhere():
    other = _texture(9).expand(N, -1, -1, -1)                # the render's background is a different picture
    render, valid = _put(other, NEW, BLUE), torch.ones(N, H, W)
    valid[:, 85:] = 0
    out, _, _ = _run(FILM, render, OLD, NEW, clean_plate=BG, clean_plate_valid=valid, color_match=False, local_match=0,
                     detail_match=False, remnant_cleanup=False)
    top, bottom = REVEALED.clone(), REVEALED.clone()
    top[:, 75:], bottom[:, :95] = False, False

    def error(where, source):
        return float((out[where] - source[where]).abs().mean())

    assert error(top, BG) < 0.005 and error(bottom, other) < 0.005
    assert error(top, other) > 0.03 and error(bottom, BG) > 0.03


def test_the_revealed_background_comes_from_other_frames_of_the_film():
    # A pan past a person who stands still in the frame. The render's background is a different picture, so only the
    # film can give the right one.
    n, pan = 24, 6
    world = _texture(1, W + pan * n)
    bg = torch.stack([world[:, pan * t:pan * t + W] for t in range(n)])
    old, new = _block(90, 126, n=n, step=0), _block(80, 114, y0=44, n=n, step=0)
    render = _put(_texture(9).expand(n, -1, -1, -1), new, BLUE)
    shown = _inside(old, 3) & (ops._dilate(new, 6) < 0.5)

    def error(source):
        out, _, report = _run(_put(bg, old, RED), render, old, new, feather=2, original_grow=2, local_match=0,
                              revealed_background=source)
        return float((out[shown] - bg[shown]).abs().mean()), report

    wrong, _ = error("render")
    right, report = error("footage")
    assert wrong > 0.04 and right < 0.015
    assert "100% of the revealed background taken from the footage" in report


def test_other_people_stay_the_real_footage():
    other = _block(135, 150)                                # inside the old person's soft edge
    film, render = _put(FILM, other, GREEN), _render(_put(_put(BG, NEW, BLUE), other, YELLOW))
    seen = _inside(other, 5)
    out, _, _ = _run(film, render, OLD, NEW)
    assert not torch.allclose(out[seen], film[seen], atol=0.1)
    out, _, _ = _run(film, render, OLD, NEW, exclude_mask=other)
    assert torch.allclose(out[seen], film[seen], atol=0.01)


def test_people_in_the_renders_mask_who_never_touch_the_old_person_are_dropped():
    other = _block(185, 205)
    film, render = _put(FILM, other, GREEN), _render(_put(_put(BG, NEW, BLUE), other, YELLOW))
    out, mask, _ = _run(film, render, OLD, torch.maximum(NEW, other))
    assert mask[other > 0.5].max() == 0
    assert torch.equal(out[other > 0.5], film[other > 0.5])


def test_search_radius_limits_how_far_the_new_person_reaches():
    reach = _block(80, 200, 70, 90, step=0)                 # touches the old person and goes on past them
    for radius, x in ((20, 175), (160, 175)):
        _, mask, _ = _run(FILM, RENDER, OLD, torch.maximum(NEW, reach), search_radius=radius, edge="grow and feather",
                          grow=0, feather=0)
        assert float(mask[0, 80, x]) == (1 if radius == 160 else 0)


@pytest.mark.parametrize("frames, x0", [([3], 190), ([2, 3, 4], 190), ([3], 120)],
                         ids=["one frame", "a few frames", "merged with the person for one frame"])
def test_single_person_ignores_detections_of_someone_else(frames, x0):
    old = OLD.clone()
    old[frames, 50:120, x0:220] = 1
    for single_person in (True, False):
        _, mask, _ = _run(FILM, RENDER, old, NEW, single_person=single_person)
        assert float(mask[3, 60:110, 200:210].max()) == (0 if single_person else 1)


def test_the_old_persons_props_go_and_other_peoples_stay():
    bag, other, their_bag = _block(126, 140, 95, 115), _block(205, 225, step=0), _block(193, 207, 95, 115, step=0)
    film = _put(_put(_put(FILM, other, GREEN), their_bag, YELLOW), bag, GREEN)
    held = _inside(bag, 3)

    out, _, _ = _run(film, RENDER, OLD, NEW, exclude_mask=other)
    assert not torch.allclose(out[held], BG[held], atol=0.1)
    out, _, _ = _run(film, RENDER, OLD, NEW, original_props_mask=torch.maximum(bag, their_bag), exclude_mask=other)
    assert torch.allclose(out[held], BG[held], atol=0.03)
    assert torch.equal(out[their_bag > 0.5], film[their_bag > 0.5])


def test_remnant_cleanup_removes_what_the_render_kept_of_the_old_person():
    old, strip = _block(90, 150), _block(128, 134, 60, 110)
    film, render = _put(BG, old, RED), _put(RENDER, strip, RED)
    left = [int((_red(_run(film, render, old, NEW, remnant_cleanup=on)[0]) > 0.25).sum()) for on in (True, False)]
    assert left[1] >= 0.95 * int(strip.sum())
    assert left[0] < 0.1 * left[1]


def _fine(x):
    """The strength of the finest detail, as the node measures grain."""
    return x - ops._blur(x.movedim(-1, 1), 1.2).movedim(1, -1)


@pytest.mark.parametrize("sigma", [0.0, 0.6, 1.0])           # white noise to coarse grain
def test_grain_at_1_matches_the_films(sigma):
    g = torch.Generator().manual_seed(3)
    noise = ops._blur(torch.randn(N, 3, H, W, generator=g), sigma).movedim(1, -1)
    noise *= 0.03 / noise.std()
    flat = torch.full((N, H, W, 3), 0.45)                    # no texture, so all of the film's fine detail is grain
    film, render = _put(flat, OLD, RED) + noise, _put(flat, NEW, BLUE)
    want = float(_fine(noise).std())
    # the render's own background shows beside the new person, or the clean plate's
    for plate in (None, flat):
        out, _, _ = _run(film, render, OLD, NEW, grain=1.0, clean_plate=plate, color_match=False, local_match=0,
                         detail_match=False)
        assert float(_fine(out)[PERSON].std()) == pytest.approx(want, rel=0.02)
        assert float(_fine(out)[REVEALED].std()) == pytest.approx(want, rel=0.06)       # a sixth as many pixels


def test_grain_is_repeatable_and_follows_its_setting():
    noise = torch.randn(FILM.shape, generator=torch.Generator().manual_seed(2)) * 0.03
    film = (FILM + noise).clamp(0, 1)

    def person(**kw):
        return _run(film, RENDER, OLD, NEW, detail_match=False, **kw)[0]

    clean, once = person(), person(grain=1.0, seed=1)
    assert torch.equal(once, person(grain=1.0, seed=1)) and not torch.equal(once, person(grain=1.0, seed=2))
    added = [float((person(grain=g, seed=1) - clean)[PERSON].std()) for g in (0.5, 1.0, 2.0)]
    assert added[1] == pytest.approx(2 * added[0], rel=0.02) and added[2] == pytest.approx(2 * added[1], rel=0.02)
    out, mask, _ = _run(film, RENDER, OLD, NEW, grain=1.0)
    assert torch.equal(out[mask == 0], film[mask == 0])      # no grain on the film


def test_detail_match_softens_a_render_sharper_than_the_film():
    soft = _put(ops._blur(BG.movedim(-1, 1), 1.5).movedim(1, -1), OLD, RED)
    weave = torch.zeros(H, W)
    weave[::4], weave[2::4] = 0.05, -0.05
    render = _put(BG, NEW, BLUE) + (weave[None] * NEW)[..., None]
    sharp, _, off = _run(soft, render, OLD, NEW, detail_match=False)
    out, _, report = _run(soft, render, OLD, NEW)
    gains = [float(g) for g in report.split("detail gains (fine to coarse) ")[1].split()]
    assert gains == sorted(gains) and gains[0] < 0.85 and gains[-1] == pytest.approx(1, abs=0.03)
    assert "detail gains" not in off
    assert float((out - BLUE)[PERSON].std()) < 0.9 * float((sharp - BLUE)[PERSON].std())     # the weave is fainter


def test_black_match_deepens_only_the_new_persons_shadows():
    shadow, coat, face = _block(100, 160, 10, 40), _block(80, 114, 80, 120), _block(80, 114, 44, 80)
    film = _put(FILM, shadow, torch.tensor([0.03, 0.02, 0.01]))
    render = _put(_put(_put(BG, shadow, torch.tensor([0.03, 0.02, 0.01])), coat, torch.tensor([0.12] * 3)), face,
                  torch.tensor([0.60, 0.50, 0.45]))
    before, after = (_run(film, render, OLD, NEW, black_match=b, detail_match=False)[0] for b in (0.0, 1.0))
    dark, light = _inside(coat, 6), _inside(face, 6)
    assert float((before - after)[dark].min()) > 0.02
    assert torch.allclose(before[light], after[light], atol=1e-5)


@pytest.mark.parametrize("generated_mask, kw, ignored", [
    (None, dict(clean_plate=BG, black_match=0.5, revealed_background="footage"),
     "clean_plate, revealed_background footage, black_match"),
    (None, dict(black_match=0.5), "black_match (needs generated_mask)"),
    (NEW, dict(clean_plate=BG, edge="grow and feather"), "clean_plate (needs generated_mask, matte per frame"),
    (NEW, dict(clean_plate=BG, black_match=0.5), None),
])
def test_the_report_names_settings_that_do_nothing(generated_mask, kw, ignored):
    report = _run(FILM, RENDER, OLD, generated_mask, **kw)[2]
    assert ("ignored: " + ignored in report) if ignored else ("ignored" not in report)


# Detail passes: a refined copy of the same person goes back over the frames, without generated_mask

HEAD = _block(90, 126, step=0)
UNDER = _put(BG, HEAD, RED)
PASTE = dict(original_grow=0, color_match=False, local_match=0, detail_match=False)


def test_tone_lock_keeps_the_light_and_takes_the_detail():
    lines = torch.zeros(H, W)
    lines[::4], lines[2::4] = 0.06, -0.06
    refined = UNDER + (lines[None] * HEAD)[..., None] + 0.08        # sharper, and brighter
    middle = _inside(HEAD, 14)

    def change(tone_lock):
        out, _, _ = _run(UNDER, refined, HEAD, grow=0, feather=2, tone_lock=tone_lock, **PASTE)
        return (out - UNDER)[middle]

    free, locked = change(0.0), change(6.0)
    assert float(free.mean()) == pytest.approx(0.08, abs=0.005)
    assert abs(float(locked.mean())) < 0.005
    assert float(locked.std()) == pytest.approx(float(free.std()), rel=0.05)


def test_snap_paste_moves_the_paste_onto_the_head_underneath():
    shifted, middle = torch.roll(UNDER, 5, 2), _inside(HEAD, 4)
    error = [float((_run(UNDER, shifted, HEAD, snap_paste=on, grow=0, feather=0, **PASTE)[0] - UNDER)[middle].abs().max())
             for on in (True, False)]
    assert error[0] < 0.01 < 0.3 < error[1]


@pytest.mark.parametrize("snap_paste", [False, True])
def test_shrink_keeps_the_paste_inside_the_outline(snap_paste):
    _, mask, _ = _run(UNDER, UNDER, HEAD, shrink=6, snap_paste=snap_paste, edge_blur=0.0, grow=0, feather=0, **PASTE)
    assert mask[ops._dilate(1 - HEAD, 2) > 0.5].max() < 0.15
    assert mask[_inside(HEAD, 10)].min() > 0.95


def test_the_paste_never_leaves_limit_mask():
    limit = _block(90, 126, 50, 85, step=0)
    _, mask, _ = _run(UNDER, UNDER, HEAD, limit_mask=limit, feather=2, **{**PASTE, "original_grow": 6})
    assert mask[ops._dilate(limit, 16) < 0.5].max() == 0
    assert mask[_inside(limit, 14)].min() > 0.99
