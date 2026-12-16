"""Match Motion Blur: blur what moves in each frame, where it is in that frame."""

import cv2
import numpy as np
import pytest
import torch

from filmcomp import motion

H, W, BLOCK, STEP, TOP, LEFT = 144, 256, 48, 8, 48, 30


def texture(seed, h, w):
    """Coarse blobs the optical flow can track, plus fine detail that shows any blur."""
    rng = np.random.default_rng(seed)
    coarse, fine = (cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), s) for s in (3.0, 0.8))
    tex = coarse / np.ptp(coarse) + 0.5 * fine / np.ptp(fine)
    return (tex - tex.min()) / np.ptp(tex)


def block_clip(n=5):
    """A still textured background with a textured block moving STEP px right per frame."""
    bg, fg = texture(1, H, W), 0.25 + 0.5 * texture(2, BLOCK, BLOCK)
    frames = np.repeat(bg[None], n, axis=0)
    for t in range(n):
        x = LEFT + STEP * t
        frames[t, TOP:TOP + BLOCK, x:x + BLOCK] = fg
    return torch.from_numpy(frames)[..., None].repeat(1, 1, 1, 3).contiguous()


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(motion.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(motion.io, "NodeOutput", lambda *args, **kwargs: args)
    return lambda frames, shutter=0.5: motion.MatchMotionBlur.execute(frames, shutter, 9, 2.0)


def smear(img, length, samples=9):
    """img averaged along x over length px, as the node samples it."""
    h, w = img.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.mean([cv2.remap(img, gx + o, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    for o in np.linspace(-length / 2, length / 2, samples, dtype=np.float32)], axis=0)


def blur_length(src, res, region):
    """The smear along x, in px, that best explains res from src in region."""
    lengths = np.arange(0, 12.25, 0.25)
    return lengths[np.argmin([np.abs(smear(src, L)[region] - res[region]).mean() for L in lengths])]


@pytest.mark.parametrize("t", [1, 2, 3])
def test_background_stays_sharp_and_block_blurs(run, t):
    frames = block_clip()
    out, report = run(frames, shutter=0.5)
    diff = (out[t] - frames[t]).abs().mean(-1).numpy()
    x = LEFT + STEP * t
    # where the block was one frame earlier, now plain background: a few px clear of the block's edge
    vacated = diff[TOP:TOP + BLOCK, x - STEP:x - 3]
    assert vacated.mean() < 0.002, vacated.mean()
    # background away from the block's path
    far = np.concatenate([diff[:TOP - 6].ravel(), diff[TOP + BLOCK + 6:].ravel()])
    assert far.mean() < 0.001, far.mean()
    # the block is smeared along x over the shutter's share of its 8 px move
    inner = np.s_[TOP + 4:TOP + BLOCK - 4, x + 4:x + BLOCK - 4]
    length = blur_length(frames[t, ..., 0].numpy(), out[t, ..., 0].numpy(), inner)
    assert 3.0 <= length <= 5.0, length
    assert "5 of 5 frames" in report


@pytest.mark.parametrize("n", [1, 2])
def test_short_clips_pass_through(run, n):
    frames = block_clip(n)
    out, report = run(frames)
    assert torch.equal(out, frames)
    assert "fewer than 3 frames" in report


def test_still_clip_is_untouched(run):
    frames = block_clip(1).repeat(4, 1, 1, 1)
    out, _ = run(frames)
    assert torch.equal(out, frames)


def test_chunks_match_one_pass(run, monkeypatch):
    frames = block_clip(7)
    monkeypatch.setattr(motion, "_CHUNK", 1000)
    whole, _ = run(frames)
    monkeypatch.setattr(motion, "_CHUNK", 2)
    assert torch.equal(run(frames)[0], whole)
