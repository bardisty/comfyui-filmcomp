"""Names Windows can't use have to stop before the run. A colon there writes the video into a hidden stream."""

from types import SimpleNamespace

import pytest
import torch

from filmcomp import stream, write

NODES = [write.WriteVideo, stream.FinishVideo]


@pytest.fixture(autouse=True)
def windows(monkeypatch):
    monkeypatch.setattr(write, "WINDOWS", True)


@pytest.mark.parametrize("node", NODES)
@pytest.mark.parametrize("prefix", ["shot_%date:yyyy-MM-dd%", "%date:yyyy-MM-dd%/shot", "C:shot", "C:/out/a:b", "take?", "a|b"])
def test_names_windows_cannot_use_are_refused_before_the_run(node, prefix):
    message = node.validate_inputs(filename_prefix=prefix)
    assert isinstance(message, str) and "%year%-%month%-%day%" in message


@pytest.mark.parametrize("node", NODES)
@pytest.mark.parametrize("prefix", ["video/shot", "%year%-%month%-%day%/shot", "C:/out/shot", "d:\\out\\shot", "", None])
def test_usable_and_linked_names_pass(node, prefix):
    assert node.validate_inputs(filename_prefix=prefix) is True


def test_other_systems_allow_a_colon(monkeypatch):
    monkeypatch.setattr(write, "WINDOWS", False)
    assert write.WriteVideo.validate_inputs(filename_prefix="12:30/shot") is True


def test_a_linked_name_is_checked_when_the_node_runs(monkeypatch):
    """ComfyUI validates a linked name as None, so the value first shows up in execute."""
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: pytest.fail("used a refused name"))
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None))
    with pytest.raises(ValueError, match="Write Video: filename_prefix contains :"):
        write.WriteVideo.execute(torch.zeros(1, 32, 32, 3), 24.0, "a:b", next(iter(write.FORMATS)), False)
    with pytest.raises(ValueError, match="Finish Video: filename_prefix contains :"):
        stream.FinishVideo.execute(None, filename_prefix="a:b")
