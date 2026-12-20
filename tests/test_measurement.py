"""State saved with a workflow follows the shot, independently of ComfyUI's execution cache."""
import json
import math

import pytest
import torch

from filmcomp import grain, measurement, optics


@pytest.mark.parametrize("node", [optics.MatchFilmOptics, grain.FilmGrainMatch])
def test_remeasure_bypasses_cache_only_when_requested(node):
    for choice in (True, "Measure once"):
        assert math.isnan(node.fingerprint_inputs(auto_detect=choice))
    for choice in (False, "Manual", "Automatic"):
        assert node.fingerprint_inputs(auto_detect=choice) is None
    assert math.isnan(node.fingerprint_inputs(auto_detect="Automatic", measurement_state="!"))


def test_no_record_or_bad_record_never_locks_automatic_or_overwrites_manual(monkeypatch):
    video = torch.zeros(1, 3, 5, 3)
    for state in (None, "", "!", "invalid", "[]", '{"version":0}', '{"version":1,"inputs":[],"values":{}}'):
        assert measurement.Measurement("Automatic", state, {}, film=video).measure
    monkeypatch.setattr(measurement, "_identity", lambda _: pytest.fail("no stored shot to compare"))
    for choice in (False, "Manual"):
        run = measurement.Measurement(choice, "invalid", {}, film=video)
        assert not run.measure and not run.changed and not run.reused
    with pytest.raises(ValueError, match="Choose Automatic"):
        measurement.Measurement("unknown", None, {})


def test_fingerprint_uses_contents_and_dimensions_across_layouts():
    frames = torch.arange(60).reshape(2, 3, 5, 2).to(torch.bfloat16)[..., 0]
    assert measurement._identity(frames) == measurement._identity(frames.contiguous())
    assert measurement._identity(frames) != measurement._identity(frames.reshape(2, 5, 3))
    assert measurement._identity(frames[:, :, :1]) == measurement._identity(frames[:, :, :1].contiguous())


@pytest.fixture
def shot(monkeypatch):
    monkeypatch.setattr(optics.io, "NodeOutput", lambda x, text, ui: ui)
    monkeypatch.setattr(optics, "_measure", lambda *args: (0.0,) * 6)
    return dict(images=torch.zeros(10, 32, 40, 3), film=torch.zeros(2, 32, 40, 3),
                measure_mask=torch.ones(1, 32, 40), strength=1, auto_detect="Automatic",
                red_shift=0, blue_shift=0, chroma_softness=0, bloom=0, halation=0, optical_softness=0)


def measure(shot):
    ui = optics.MatchFilmOptics.execute(**shot)
    shot.update(ui["filmcomp_detected"][0])
    shot["measurement_state"] = ui["filmcomp_measurement"][0]["state"]
    return ui


@pytest.mark.parametrize("key", ["images", "film", "measure_mask"])
def test_auto_reuses_until_input_changes_even_if_size_is_identical(shot, key):
    measure(shot)
    assert shot["auto_detect"] == "Automatic"
    saved = shot["measurement_state"]
    assert len(saved) < 1024 and len(json.loads(saved)["inputs"][key]) == 64
    shot.update(strength=0.6, mask=torch.zeros(1, 32, 40), images=shot["images"].clone())
    ui = optics.MatchFilmOptics.execute(**shot)
    assert "filmcomp_detected" not in ui and "Reusing" in ui["text"][0]
    shot[key].flatten()[-1] += 0.001
    measure(shot)
    assert shot["measurement_state"] != saved


def test_forced_auto_and_automatic_edits_calibrate_again(shot):
    measure(shot)
    shot["measurement_state"] = "!" + shot["measurement_state"]
    measure(shot)
    assert shot["auto_detect"] == "Automatic" and not shot["measurement_state"].startswith("!")
    shot["red_shift"] = 0.4
    measure(shot)
    assert shot["red_shift"] == 0


@pytest.mark.parametrize("mode", ["Automatic", "Measure once"])
def test_button_request_is_cacheable_after_failure_or_bypass(shot, monkeypatch, mode):
    measure(shot)
    saved = shot["measurement_state"]
    request = json.dumps(dict(json.loads(saved), request=12))
    shot.update(auto_detect=mode, measurement_state=request)
    for node in (optics.MatchFilmOptics, grain.FilmGrainMatch):
        assert node.fingerprint_inputs(**shot) is None
        assert node.fingerprint_inputs(auto_detect=mode, measurement_state='{"request":13}') is None
    shot.update(strength=0)
    assert "filmcomp_detected" not in optics.MatchFilmOptics.execute(**shot)
    shot.update(strength=1)
    monkeypatch.setattr(optics, "_measure", lambda *args: (None,) * 6)
    ui = optics.MatchFilmOptics.execute(**shot)
    assert ui["filmcomp_measurement"][0]["failed"]
    assert "filmcomp_detected" not in ui
    # A new request forces measurement even with matching saved inputs and controls.
    monkeypatch.setattr(optics, "_measure", lambda *args: (0.0,) * 6)
    shot.update(measurement_state=json.dumps(dict(json.loads(saved), request=13)))
    measure(shot)
    assert shot["measurement_state"] == saved


def test_once_then_manual_keeps_adjustments_and_detects_a_changed_shot(shot, monkeypatch):
    shot["auto_detect"] = "Measure once"
    measure(shot)
    assert shot["auto_detect"] == "Manual"
    monkeypatch.setattr(optics, "_measure", lambda *args: pytest.fail("measured in Manual"))
    del shot["film"]
    ui = optics.MatchFilmOptics.execute(**shot)
    assert "Using measured values" in ui["text"][0] and "WARNING" not in ui["text"][0]
    shot["optical_softness"] = 0.43
    shot["images"][0] += 0.5
    ui = optics.MatchFilmOptics.execute(**shot)
    assert "filmcomp_detected" not in ui
    assert ui["filmcomp_measurement"][0]["changed"] == ["images"]
    assert "Adjusted" in ui["text"][0] and "0.43 px" in ui["text"][0]
    # Connected Boolean controls disable the button. Point the user to the control they can change.
    shot["auto_detect"] = False
    report = optics.MatchFilmOptics.execute(**shot)["text"][0]
    assert "set auto_detect to true" in report and "click Remeasure" not in report


def test_no_switch_or_writeback_when_bypassed_or_measurement_fails(shot, monkeypatch):
    measure(shot)
    shot.update(auto_detect="Measure once", strength=0)
    assert "filmcomp_detected" not in optics.MatchFilmOptics.execute(**shot)
    monkeypatch.setattr(optics, "_measure", lambda *args: (None,) * 6)
    shot.update(strength=1)
    ui = optics.MatchFilmOptics.execute(**shot)
    assert ui["filmcomp_measurement"][0] == {"mode": "Measure once", "failed": True}
    assert "filmcomp_detected" not in ui
