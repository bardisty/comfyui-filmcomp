# Clean Static Area

**Clean Static Area** removes moving objects from a static background by taking each pixel's median over the frames where nothing covers it, with optional neighbor inpainting (`fill_unseen`) for pixels that are never clear. Connect the camera track on a stabilized canvas so each frame only contributes inside its valid footprint. Leave `mask` unconnected to clean the whole frame, or connect one to clean part of it. *(Example [01](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#01-remove-traffic-from-a-film-shot))*

## Inputs

- **frames** (IMAGE). The shot, stabilized if the camera moves.
- **mask** (MASK, optional). The area to clean (one mask). A mask the size of the frames is used as it is; a mask the size of the original shot is moved with the track. Leave it unconnected to clean the whole frame, a stabilized canvas's margins included.
- **track** (FILMCOMP_CAMERA_TRACK, optional). The track the frames were stabilized with, to move shot-sized masks onto the stabilized canvas.
- **exclude** (MASK, optional). What to remove, per frame, in the original shot (e.g. SAM 3 masks of the person). Frames where it covers a pixel don't count for that pixel.
- **exclude_grow** (INT, default `16`). Grow exclude by this many px (motion blur and soft edges the matte misses).
- **min_frames** (INT, default `8`). A pixel is cleaned only if it is visible in at least this many frames.
- **fill_unseen** (BOOLEAN, off by default). Fill the pixels visible in too few frames from the cleaned pixels around them (spatial inpainting), so the whole area is cleaned. Good for smooth surfaces like car paint; on detailed areas leave them to a model instead.
- **grow** (INT, default `0`). Grow the area by this many px.
- **feather** (FLOAT, default `4.0`). Edge softness, px.
- **percentile** (INT, default `50`). 50 = median of the frames that count.

## Outputs

- **frames** (IMAGE). The shot with the area cleaned on every frame.
- **mask** (MASK). Where the frames were cleaned, with its soft edge.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
