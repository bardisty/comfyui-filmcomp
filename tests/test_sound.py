"""The sound has to reach the exported file, and nobody should have to find out by playing it that it runs too long."""

import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from filmcomp import write

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "example_workflows").glob("*.json"))
FPS = Fraction(24)


def _audio(seconds, rate=48000):
    return {"waveform": torch.zeros(1, 2, round(seconds * rate)), "sample_rate": rate}


@pytest.mark.parametrize("seconds,warns", [(5, True), (1.8, True), (1.75, False), (40 / 24, False), (1, False)])
def test_warns_only_when_the_sound_outlasts_the_picture(seconds, warns):
    note = write._sound_note(_audio(seconds), None, 40, FPS)      # 40 frames at 24 fps are 1.67 s
    assert note.startswith("\nWARNING: the sound lasts") == warns and bool(note) == warns


def test_a_slow_rate_still_allows_two_frames():
    assert write._sound_note(_audio(5.3), None, 30, Fraction(6)) == ""
    assert "5.40 s and the picture 5.00 s" in write._sound_note(_audio(5.4), None, 30, Fraction(6))


def test_says_when_the_films_sound_was_left_out(tmp_path):
    fmt = next(iter(write.FORMATS))
    loud, silent = str(tmp_path / "loud.mov"), str(tmp_path / "silent.mov")
    write._write(loud, torch.zeros(4, 32, 48, 3), "24/1", fmt, _audio(4 / 24))
    write._write(silent, torch.zeros(4, 32, 48, 3), "24/1", fmt)
    note = lambda audio, path: write._sound_note(audio, path and SimpleNamespace(path=path), 4, FPS)
    assert "the file is silent" in note(None, loud) and "WARNING" not in note(None, loud)
    assert note(None, silent) == note(None, None) == note(None, str(tmp_path / "gone.mov")) == ""
    assert note(_audio(4 / 24), loud) == ""


def _origin(workflow, node, name):
    """The node an input comes from, through KJNodes' Set and Get."""
    nodes, links = {n["id"]: n for n in workflow["nodes"]}, {link[0]: link for link in workflow["links"]}
    link = next(i["link"] for i in node["inputs"] if i["name"] == name)
    if link is None:
        return None
    source, slot = nodes[links[link][1]], links[link][2]
    if source["type"] == "GetNode":
        key = source["widgets_values"][0]
        setter = next(n for n in workflow["nodes"] if n["type"] == "SetNode" and n["widgets_values"][0] == key)
        source, slot = nodes[links[setter["inputs"][0]["link"]][1]], links[setter["inputs"][0]["link"]][2]
    return source["id"], source["type"], source["outputs"][slot]["name"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem[:3])
def test_every_example_that_exports_keeps_the_sound(path):
    workflow = json.loads(path.read_text(encoding="utf8"))
    for node in workflow["nodes"]:
        if node["type"] != "FilmCompWriteVideo":
            continue
        audio, fps = _origin(workflow, node, "audio"), _origin(workflow, node, "fps")
        assert audio is not None, "Write Video has no audio"
        # the clip that sets the frame rate is the one the sound belongs to, except where a model makes the sound (02)
        assert audio[1] == "VAEDecodeAudio" or (audio[0] == fps[0] and audio[2] == "audio")
