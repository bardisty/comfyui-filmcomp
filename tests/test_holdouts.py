import pytest
import torch

from filmcomp import composite, detail, ops


def test_holdout_overlap_and_ends():
    weights = composite._holdout_weights(10, '0-1, 5-6, 9-12, 20-30', 2)
    assert weights.tolist() == pytest.approx([0, 0, 1/3, 2/3, 1/3, 0, 0, 1/3, 1/3, 0])
    assert composite._holdout_weights(4, '1-1', 0).tolist() == [1, 0, 1, 1]


@pytest.mark.parametrize('ranges', ['7-3', '-1-4', '1-2,', '1-2-3', '4.5', 'all', '1-2; 4', '3-5 and 4 more runs'])
def test_invalid_holdout(ranges):
    with pytest.raises(ValueError, match='holdout_frames needs frames and ranges such as 12-19, 47'):
        composite._holdout_weights(10, ranges, 2)


@pytest.mark.parametrize('ranges', ['2-4, 7', '2\u20134, 7', '2 \u2014 4,7-7', ' 2\u22124 ,7 '])
def test_single_frames_and_pasted_dashes(ranges):
    assert composite._ranges(ranges) == [(2, 4), (7, 7)]


def test_frames_paste_from_the_reports():
    from filmcomp.camera import _frame_list
    held = [2, 3, 4, 7, 9]
    weights = composite._holdout_weights(12, _frame_list(held), 0)
    assert [t for t, w in enumerate(weights.tolist()) if w == 0] == held


def test_a_range_past_the_end_is_reported():
    assert composite._past_the_end(48, '') == composite._past_the_end(48, '12-19, 40-60') == ''
    assert composite._past_the_end(48, '12-19, 60') == 'WARNING: holdout_frames 60 is past the end. The last frame is 47.\n'
    assert 'holdout_frames 48-50 and 60 are past the end' in composite._past_the_end(48, '48-50, 60')


@pytest.mark.parametrize('node', [composite.ReplacementComposite, detail.DetailComposite])
def test_a_typo_stops_the_run_before_it_starts(node):
    assert node.validate_inputs(holdout_frames='12-19, 47') is True
    assert node.validate_inputs(holdout_frames='') is node.validate_inputs(holdout_frames=None) is True
    assert node.validate_inputs(holdout_frames='19-12').startswith('holdout_frames needs')


def test_holdout_matches_actual_matte(monkeypatch):
    monkeypatch.setattr(composite.comfy.model_management, 'get_torch_device', lambda: 'cpu')
    monkeypatch.setattr(composite.io, 'NodeOutput', lambda *args, **kwargs: args)
    monkeypatch.setattr(ops, 'BATCH', 3)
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
