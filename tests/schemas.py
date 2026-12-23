"""The node schemas as plain data, read without ComfyUI. conftest.py's stand-ins swallow them, so this loads a second copy
of the pack against a stand-in that records what each node declares."""

import asyncio
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("comfy_api.latest", "comfy_api.latest.io")


class _Kind:
    """io.Image, io.Combo or io.Custom("..."): its Input and Output calls become plain records."""

    def __init__(self, name):
        self.name = name

    def Input(self, id, display_name=None, optional=False, tooltip=None, **kwargs):
        if isinstance(id, SimpleNamespace):    # io.MultiType wraps an input that accepts other types too
            return id
        return SimpleNamespace(kind=self.name, id=id, display_name=display_name, optional=optional, tooltip=tooltip,
                               **kwargs)

    def Output(self, id=None, display_name=None, tooltip=None, **kwargs):
        return SimpleNamespace(kind=self.name, id=id, display_name=display_name, tooltip=tooltip, **kwargs)


class _Recorder(ModuleType):
    Schema = SimpleNamespace
    ComfyNode = type("ComfyNode", (), {"hidden": None})
    Custom = _Kind
    Hidden = ControlAfterGenerate = FolderType = MagicMock()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Kind(name.upper())


@lru_cache(maxsize=1)
def schemas():
    """{node_id: schema} for every node of the pack, in the order ComfyUI registers them. A schema has the arguments of
    io.Schema as attributes, with inputs and outputs as lists of records."""
    kept = {name: sys.modules.get(name) for name in MODULES}
    io = _Recorder("comfy_api.latest.io")
    latest = ModuleType("comfy_api.latest")
    latest.io, latest.ui, latest.ComfyExtension = io, MagicMock(), object
    sys.modules.update({"comfy_api.latest": latest, "comfy_api.latest.io": io})
    try:
        spec = importlib.util.spec_from_file_location("filmcomp_schemas", ROOT / "filmcomp" / "__init__.py",
                                                      submodule_search_locations=[str(ROOT / "filmcomp")])
        pack = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        found = [node.define_schema() for node in asyncio.run(pack.FilmCompExtension().get_node_list())]
    finally:
        for name, module in kept.items():
            sys.modules.pop(name) if module is None else sys.modules.__setitem__(name, module)
    return {schema.node_id: schema for schema in found}
