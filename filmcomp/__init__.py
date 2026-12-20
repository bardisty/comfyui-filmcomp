"""FilmComp: ComfyUI nodes for putting generated material into real film footage convincingly.

Composite (match color, grain, sharpness and edges to the film), crops for regenerating a region at a model's canvas,
camera tracking and stabilizing, mattes, clean plates, and film grain matching.
"""
from comfy_api.latest import ComfyExtension


class FilmCompExtension(ComfyExtension):
    async def on_load(self):
        from server import PromptServer
        from .memory import register_routes

        server = getattr(PromptServer, "instance", None)
        if server is not None:
            register_routes(server.routes)

    async def get_node_list(self):
        from . import (camera, check, compare, composite, crop, detail, film_grain, finish, grain, inspect_repair, look,
                       matte, motion, optics, plate, profile, profile_io, shadow, stream, write)
        return [*camera.NODES, *composite.NODES, *detail.NODES, *crop.NODES, *matte.NODES, *plate.NODES, *shadow.NODES,
                *grain.NODES, *film_grain.NODES, *look.NODES, *optics.NODES, *motion.NODES, *write.NODES, *compare.NODES,
                *profile.NODES, *profile_io.NODES, *finish.NODES, *check.NODES, *stream.NODES, *inspect_repair.NODES]


async def comfy_entrypoint() -> FilmCompExtension:
    return FilmCompExtension()
