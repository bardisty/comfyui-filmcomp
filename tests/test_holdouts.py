import pytest
import torch

from filmcomp import composite


def test_holdout_overlap_and_ends():
    weights = composite._holdout_weights(10, '0-1, 5-6, 9-12, 20-30', 2)
    assert weights.tolist() == pytest.approx([0, 0, 1/3, 2/3, 1/3, 0, 0, 1/3, 1/3, 0])
    assert composite._holdout_weights(4, '1-1', 0).tolist() == [1, 0, 1, 1]


@pytest.mark.parametrize('ranges', ['7-3', '1,4', '-1-4', '1-2,'])
def test_invalid_holdout(ranges):
    with pytest.raises(ValueError):
        composite._holdout_weights(10, ranges, 2)


def test_holdout_matches_actual_matte(monkeypatch):
    monkeypatch.setattr(composite.comfy.model_management, 'get_torch_device', lambda: 'cpu')
    monkeypatch.setattr(composite.io, 'NodeOutput', lambda *args, **kwargs: args)
    monkeypatch.setattr(composite, 'BATCH', 3)
    original = torch.zeros(7, 48, 48, 3)
    mask = torch.zeros_like(original[..., 0])
    mask[:, 10:38, 10:38] = 1
    def run(ranges):
        return composite.ReplacementComposite.execute(
            original, torch.ones_like(original), mask, grow=0, feather=0, search_radius=0,
            temporal_radius=0, color_match=False, grain=0, single_person=False, local_match=0,
            detail_match=False, holdout_frames=ranges, holdout_fade=1)
    full, matte = run('')
    out, alpha = run('2-4')
    w = torch.tensor([1, .5, 0, 0, 0, .5, 1])[:, None, None]
    assert matte.max() == 1
    assert torch.allclose(alpha, matte * w)
    assert torch.allclose(out, full * w[..., None])
