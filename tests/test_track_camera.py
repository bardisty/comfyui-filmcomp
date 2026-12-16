"""Track Camera on synthetic shots: a good pan tracks exactly, and the report says when a fit can't be trusted."""
import re

import cv2
import numpy as np
import pytest
import torch

from filmcomp import camera

H, W = 120, 176
PAN = np.array([1.7, 0.6])          # px per frame the picture moves by


def _texture(seed, h, w):
    t = cv2.GaussianBlur(np.random.default_rng(seed).random((h, w)).astype(np.float32), (0, 0), 1.5)
    return np.repeat(((t - t.min()) / (t.max() - t.min()))[..., None], 3, 2)


def _at(img, x, y):
    """The (W, H) window of img whose top-left corner is at (x, y), with subpixel accuracy."""
    return cv2.warpAffine(img, np.float32([[1, 0, -x], [0, 1, -y]]), (W, H), flags=cv2.INTER_CUBIC)


def _shot(n=7, blank=None, moving_half=False):
    bg, other = _texture(0, H + 80, W + 80), _texture(7, H + 80, W + 80)
    out = []
    for t in range(n):
        f = _at(bg, 20 + PAN[0] * t, 20 + PAN[1] * t)
        if moving_half:             # the left half is something else moving the other way
            f[:, : W // 2] = _at(other, 40 - 2.5 * t, 20 - 1.5 * t)[:, : W // 2]
        if t == blank:
            f[:] = 0.5
        out.append(f)
    return torch.from_numpy(np.clip(np.stack(out), 0, 1))


@pytest.fixture
def track(monkeypatch):
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kwargs: args)

    def run(frames, model=camera.MODELS[0]):
        return camera.TrackCamera.execute(frames, model, -1, 24)
    return run


@pytest.mark.parametrize("model", camera.MODELS)
def test_good_pan_tracks_the_true_move_without_warnings(track, model):
    result, report = track(_shot(), model)
    ref = result["reference"]
    for t, M in enumerate(result["matrices"]):
        want = np.array([[1, 0, PAN[0] * (t - ref)], [0, 1, PAN[1] * (t - ref)], [0, 0, 1]])
        corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float64).T
        got, exp = np.array(M) @ corners, want @ corners
        assert np.abs(got[:2] / got[2] - exp[:2]).max() < 0.2, (t, M)
    assert "WARNING" not in report
    assert "100% of the tracked features agree with the fit" in report


def test_half_the_picture_moving_shows_low_agreement_without_a_warning(track):
    # Half the matches belong to something moving on its own. The share that agrees is reported, but it isn't a warning:
    # on film with the traffic excluded, good fits go down to half too
    result, report = track(_shot(moving_half=True))
    assert "WARNING" not in report
    lowest = int(re.search(r"agree with the fit \(median, lowest (\d+)%", report).group(1))
    assert lowest < 70


def test_too_few_agreeing_features_is_reported_weak(track, monkeypatch):
    monkeypatch.setattr(camera, "MIN_FEATURES", 10 ** 6)     # every frame is short of agreeing features
    result, report = track(_shot())
    assert report.startswith("WARNING: 6 of 7 frames have fewer than 1000000 features that agree with the fit")
    assert "no frame other than the reference has a reliable fit" in report


def test_blank_frame_reports_the_failed_fits(track):
    result, report = track(_shot(n=9, blank=4))
    first = report.splitlines()[0]
    assert first.startswith("WARNING: The fit failed on 1 of 9 frames")
    assert "frame to frame on frames 4 " in first and "against the reference on frames 4 " in first
    assert "frames 4)" not in report     # a failed frame isn't counted again as weak
    # Frame 5 couldn't be fitted to the blank frame 4 either, but the fit to the reference recovered it.
    assert "The frame-to-frame fit failed on frames 5; the fit to the reference corrected them." in report
    ref = result["reference"]
    assert np.allclose(np.array(result["matrices"][5])[:2, 2], PAN * (5 - ref), atol=0.2)


def test_one_frame_is_not_reported_as_a_failure(track):
    result, report = track(_shot(n=1))
    assert result["matrices"] == [np.eye(3).tolist()]
    assert "WARNING" not in report and "one frame, nothing to fit" in report


def test_reference_frame_is_never_reported_as_failed(monkeypatch):
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kwargs: args)
    result, report = camera.TrackCamera.execute(_shot(n=9, blank=4), camera.MODELS[0], 5, 24)
    assert result["reference"] == 5
    first = report.splitlines()[0]
    assert first.startswith("WARNING: The fit failed on 1 of 9 frames") and "frames 4-5" not in first


def _track_of(*matrices, w=W, h=H):
    return {"model": camera.MODELS[0], "reference": 0, "width": w, "height": h,
            "matrices": [np.asarray(M, np.float64).tolist() for M in matrices]}


def _perspective(g):
    """A homography whose w is 1 at x = 0 and 1 + g at x = W (g = -1: the right edge at infinity)."""
    return [[1, 0, 0], [0, 1, 0], [g / W, 0, 1]]


@pytest.mark.parametrize("g", [-1.5, -1.0, -0.95])     # behind the camera, at infinity, 20 times stretched
def test_margins_refuse_a_corner_at_or_past_infinity(g):
    track = _track_of(np.eye(3), _perspective(g), np.eye(3), _perspective(g), _perspective(g))
    with pytest.raises(ValueError, match=r"^Stabilize: the camera fit on frames 1, 3-4 sends a corner of the frame "
                                         r"to or past infinity.*similarity model"):
        camera._margins(track, "Stabilize")


@pytest.mark.filterwarnings("error")      # the readable error comes without a numpy warning before it
@pytest.mark.parametrize("broken", [np.full((3, 3), np.nan), [[1, 0, 0], [0, 1, 0], [np.inf, 0, 1]],
                                    [[1e308, 0, 0], [0, 1e308, 0], [1e308, 1e308, 1]]])
def test_margins_refuse_a_broken_matrix_without_a_node_name(broken):
    with pytest.raises(ValueError, match=r"^Camera track: the camera fit on frames 1 "):
        camera._margins(_track_of(np.eye(3), broken))


def test_margins_keep_strong_but_finite_perspective_and_ignore_the_matrix_sign():
    M = np.array([[1, 0, -30], [0, 1, 12], [0, 0, 1]]) @ np.array(_perspective(4.0))   # 5 times stretched, moved
    margins = camera._margins(_track_of(np.eye(3), M))
    assert margins == camera._margins(_track_of(np.eye(3), -2.5 * M))
    assert margins[0] == 32 and margins[2] > W


@pytest.mark.parametrize("model", camera.MODELS[1:])
def test_similarity_and_translation_fits_keep_w_at_1(model):
    # so the corner check above can't refuse a track made with them
    rng = np.random.default_rng(3)
    src = rng.random((200, 2)).astype(np.float32) * [W, H]
    angle, scale = 0.3, 1.4
    A = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    M, _ = camera._fit(src, (src @ A.T + [9, -4]).astype(np.float32), model)
    assert M[2].tolist() == [0.0, 0.0, 1.0]


@pytest.mark.filterwarnings("ignore:divide by zero")    # the camera path's center point is at infinity too
def test_track_camera_stops_on_a_fit_that_sends_a_corner_past_infinity(monkeypatch):
    # Every fit is P: frame t chains to P^t, the reference (2) maps them to P^(t-2), and the two refinement passes
    # make it P^t again, so frame 0 ends on the identity and frames 1, 3 and 4 send the right edge past infinity
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args, **kwargs: args)
    monkeypatch.setattr(camera, "_fit", lambda src, dst, model: (np.array(_perspective(-2.0)), len(src)))
    with pytest.raises(ValueError, match=r"^Track Camera: the camera fit on frames 1, 3-4 sends a corner of the "
                                         r"frame to or past infinity"):
        camera.TrackCamera.execute(_shot(n=5), camera.MODELS[0], 2, 24)
