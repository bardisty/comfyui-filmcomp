"""Stand-ins for the ComfyUI modules the node files import at module level, so the pure helpers can be tested
without a ComfyUI install. Anything a node class touches while being defined resolves to a MagicMock; ComfyNode and
ComfyExtension are real classes so the node classes can subclass them."""
import sys
import types
from unittest.mock import MagicMock

import pytest
from hypothesis import settings


class _StubMock(MagicMock):
    """A MagicMock that keeps the children it creates in its instance __dict__. pytest's monkeypatch restores an
    attribute only if it finds it there, and deletes it otherwise; a plain MagicMock keeps its children elsewhere, so
    patching one (such as ui.PreviewVideo) deleted it for every later test."""

    def __getattr__(self, name):
        value = super().__getattr__(name)
        object.__setattr__(self, name, value)
        return value


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _StubMock(name="%s.%s" % (self.__name__, name))
        setattr(self, name, value)
        return value


def _stub(name, **attrs):
    mod = _Stub(name)
    mod.__dict__.update(attrs)
    sys.modules.setdefault(name, mod)
    return sys.modules[name]


class _ComfyNode:
    hidden = None


class _ComfyExtension:
    pass


comfy = _stub("comfy")
for sub in ("cli_args", "model_management", "nested_tensor", "utils"):
    setattr(comfy, sub, _stub("comfy." + sub))
_stub("folder_paths")
_stub("comfy_api")
_stub("comfy_api.latest", ComfyExtension=_ComfyExtension, io=_stub("comfy_api.latest.io", ComfyNode=_ComfyNode))


@pytest.fixture
def decoded_lengths():
    """The lengths PyAV may read back. Before 19 it keeps the silence that fills up AAC's last 1024-sample frame."""
    def lengths(samples, codec):
        return {samples, -(-samples // 1024) * 1024} if codec == "aac" else {samples}
    return lengths


settings.register_profile("ci", max_examples=300, deadline=None)
settings.register_profile("dev", max_examples=100, deadline=None)
settings.load_profile("dev")
