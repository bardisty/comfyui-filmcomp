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


def test_half_the_picture_moving_is_reported_weak(track):
    result, report = track(_shot(moving_half=True))
    assert report.startswith("WARNING: ")
    assert "fewer than 70% of their tracked features" in report.splitlines()[0]
    runs = re.search(r"\(frames ([\d, -]+)\)", report).group(1).split(", ")
    weak = {t for r in runs for t in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)}
    assert len(weak) >= 3
    worst = re.search(r"worst frame [\d.]+ px, frame (\d+)\)", report)   # the residual leaves weak frames out
    assert int(worst.group(1)) not in weak if worst else "no frame other than the reference has a reliable fit" in report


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
