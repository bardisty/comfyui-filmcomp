"""FilmComp: ComfyUI nodes for putting generated material into real film footage convincingly.

Composite (match color, grain, sharpness and edges to the film), crops for regenerating a region at a model's canvas,
camera tracking and stabilizing, mattes, clean plates, film grain matching, and a Topaz upscaler.
"""
from comfy_api.latest import ComfyExtension


class FilmCompExtension(ComfyExtension):
    async def get_node_list(self):
        from . import camera, composite, crop, detail, film_grain, grain, look, matte, motion, optics, plate, shadow, upscale_topaz, write
        return [*camera.NODES, *composite.NODES, *detail.NODES, *crop.NODES, *matte.NODES, *plate.NODES, *shadow.NODES, *grain.NODES, *film_grain.NODES, *look.NODES, *optics.NODES, *motion.NODES, *write.NODES,
                *upscale_topaz.NODES]


async def comfy_entrypoint() -> FilmCompExtension:
    return FilmCompExtension()
