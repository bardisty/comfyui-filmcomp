"""An exported file has to open its workflow again when it is dropped on ComfyUI's canvas, as Save Video's does."""

import json
from types import SimpleNamespace

import av
import pytest
import torch

from filmcomp import stream, write

WORKFLOW = {"id": "a", "nodes": [{"id": 3, "type": "FilmCompWriteVideo"}], "links": [], "version": 0.4, "note": "Zürich"}
PROMPT = {"3": {"class_type": "FilmCompWriteVideo", "inputs": {"text": "a red car"}}}


@pytest.fixture(params=["Write Video", "Finish Video"])
def export(request, tmp_path, monkeypatch):
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=False))
    monkeypatch.setattr(write.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: (str(tmp_path), "test", 1, "", ""))
    monkeypatch.setattr(stream.comfy.model_management, "get_free_memory", lambda dev: 4 << 30)
    hidden = SimpleNamespace(prompt=PROMPT, extra_pnginfo={"workflow": WORKFLOW}, unique_id=None)
    frames = torch.rand(3, 32, 48, 3)
    source = str(tmp_path / "source.mov")
    write._write(source, frames, "24/1", next(iter(write.FORMATS)))
    video = SimpleNamespace(get_active_trim_window=lambda: (0.0, 0.0), get_stream_source=lambda: source)

    def run(fmt=next(iter(write.FORMATS)), **kwargs):
        if request.param == "Write Video":
            monkeypatch.setattr(write.WriteVideo, "hidden", hidden)
            write.WriteVideo.execute(frames, 24.0, "test", fmt, True, **kwargs)
        else:
            monkeypatch.setattr(stream.FinishVideo, "hidden", hidden)
            stream.FinishVideo.execute(video, strength=0, filename_prefix="test", format=fmt, **kwargs)
        ext = write.FORMATS[fmt]["ext"]
        files = ["test_00001_." + ext] + ([] if ext == "mp4" else ["test_00001_review.mp4"])
        tags = []
        for name in files:
            with av.open(str(tmp_path / name)) as c:
                assert len(list(c.decode(video=0))) == 3
                tags.append({k.lower(): v for k, v in c.metadata.items()})   # Matroska may change the case
        return tags, json.loads((tmp_path / "test_00001_.json").read_text(encoding="utf8"))

    return run


FORMATS = [f for f, spec in write.FORMATS.items() if "alpha" not in spec]


@pytest.mark.parametrize("fmt", FORMATS)
def test_every_file_opens_the_workflow(export, fmt):
    tags, side = export(fmt)
    for found in tags:
        assert json.loads(found["workflow"]) == WORKFLOW and json.loads(found["prompt"]) == PROMPT
    # ComfyUI reads the sidecar as a workflow file, which needs the workflow's own keys at the top
    assert {k: side[k] for k in WORKFLOW} == WORKFLOW
    assert side["prompt"] == PROMPT and side["frames"] == 3 and side["file"].startswith("test_00001_")


def test_switched_off_only_the_sidecar_has_it(export):
    tags, side = export(embed_workflow=False)
    assert all("workflow" not in found and "prompt" not in found for found in tags)
    assert side["nodes"] == WORKFLOW["nodes"] and side["prompt"] == PROMPT


def test_disable_metadata_leaves_it_out_everywhere(export, monkeypatch):
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=True))
    tags, side = export()
    assert all("workflow" not in found and "prompt" not in found for found in tags)
    assert "nodes" not in side and "prompt" not in side and side["frames"] == 3


def test_a_workflow_never_replaces_the_sidecars_own_facts(monkeypatch):
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=False))
    side = write.sidecar("a.mov", None, 7, 48, 32, "24/1", "fmt", PROMPT, workflow={"frames": "x", "prompt": "y", "nodes": []})
    assert side["frames"] == 7 and side["prompt"] is PROMPT and side["nodes"] == []
