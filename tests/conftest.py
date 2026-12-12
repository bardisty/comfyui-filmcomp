"""Stand-ins for the ComfyUI modules the node files import at module level, so the pure helpers can be tested
without a ComfyUI install. Anything a node class touches while being defined resolves to a MagicMock; ComfyNode and
ComfyExtension are real classes so the node classes can subclass them."""
import sys
import types
from unittest.mock import MagicMock

from hypothesis import settings


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name="%s.%s" % (self.__name__, name))
        setattr(self, name, value)
        return value


def _stub(name, **attrs):
    mod = _Stub(name)
    mod.__dict__.update(attrs)
    sys.modules.setdefault(name, mod)
    return sys.modules[name]


class _ComfyNode:
    pass


class _ComfyExtension:
    pass


comfy = _stub("comfy")
for sub in ("cli_args", "model_management", "nested_tensor", "utils"):
    setattr(comfy, sub, _stub("comfy." + sub))
_stub("folder_paths")
_stub("comfy_api")
_stub("comfy_api.latest", ComfyExtension=_ComfyExtension, io=_stub("comfy_api.latest.io", ComfyNode=_ComfyNode))

settings.register_profile("ci", max_examples=300, deadline=None)
settings.register_profile("dev", max_examples=100, deadline=None)
settings.load_profile("dev")
