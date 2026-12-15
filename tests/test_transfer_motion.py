"""Transfer camera motion without resampling the rendered insert twice."""

import numpy as np
import pytest
import torch

from filmcomp import camera


def track(dx):
    m = np.eye(3)
    m[0, 2] = -dx
    return dict(width=48, height=32, reference=0, matrices=[np.eye(3).tolist(), m.tolist()])


def test_transfer_render_motion(monkeypatch):
    monkeypatch.setattr(camera.io, "NodeOutput", lambda *args: args)
    restore = camera.RestoreCameraMove.execute
    frames = torch.zeros(2, 32, 48, 3)
    frames[0, 12, 20] = 1
    frames[1, 12, 25] = 1
    mask = frames[..., 0]
    result, matte = restore(frames, track(-3), mask, render_track=track(5))
    assert torch.equal(result[0], frames[0])
    assert torch.equal(result[1], frames[0].roll(-3, 1))
    assert torch.equal(matte, result[..., 0])
    assert torch.equal(restore(frames, track(5), render_track=track(5))[0], frames)
    assert torch.equal(restore(frames[:1].expand_as(frames), track(-3))[0], result)


@pytest.mark.parametrize("change", [dict(reference=1), dict(width=32), dict(matrices=[])])
def test_reject_incompatible_render_track(change):
    with pytest.raises(ValueError, match="Restore Camera Move"):
        camera.RestoreCameraMove.execute(torch.zeros(2, 32, 48, 3), track(-3), render_track=track(5) | change)
