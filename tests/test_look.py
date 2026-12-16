import types

import pytest

from filmcomp import composite, look


class _Kind:
    """Stands in for io.Float, io.Image and so on: Input() records the name and keyword arguments."""

    def __init__(self, kind):
        self.kind = kind

    def Input(self, name, **kwargs):
        return {"kind": self.kind, "name": name, **kwargs}

    def Output(self, **kwargs):
        return kwargs

    def __getattr__(self, name):
        return name


class _RecordingIO(types.SimpleNamespace):
    def Schema(self, **kwargs):
        return kwargs

    def __getattr__(self, kind):
        return _Kind(kind)


def _inputs(module, node, monkeypatch):
    monkeypatch.setattr(module, "io", _RecordingIO())
    return {spec["name"]: spec for spec in node.define_schema()["inputs"]}


@pytest.mark.parametrize("module, node, name, default", [
    (composite, composite.ReplacementComposite, "grain", 0.0),
    (look, look.MatchFilmLook, "soften", 0.0),
])
def test_finishing_defaults_follow_the_recipe(monkeypatch, module, node, name, default):
    # Film Grain Match adds grain and Match Film Optics softens later in the recipe, so a newly placed node does neither.
    spec = _inputs(module, node, monkeypatch)[name]
    assert spec["default"] == default
    assert spec["min"] <= default <= spec["max"]
