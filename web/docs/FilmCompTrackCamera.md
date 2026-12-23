# Track Camera

**Track Camera** tracks background features outside an exclude mask and solves each frame's transform against a single reference frame, so tracking error doesn't build up over the shot. *(Examples [01](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#01-remove-traffic-from-a-film-shot), [06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot))*

## Inputs

- **frames** (IMAGE). The shot.
- **exclude** (MASK, optional). Areas not to track: the region you replace, people, anything that moves on its own (one mask for the whole shot or one per frame).
- **model** (COMBO, default `homography (pan, tilt, zoom)`). homography: pans, tilts and zooms (exact for a camera turning on a tripod). similarity: shift, rotation and scale only. translation: shift only.
- **reference_frame** (INT, default `-1`). Frame the others are lined up with. -1 = the frame in the middle of the camera path, which keeps the areas the camera never saw as small as possible.
- **exclude_grow** (INT, default `24`). Grow the exclude mask by this many px before tracking.

## Outputs

- **track** (FILMCOMP_CAMERA_TRACK). For Stabilize, Restore Camera Move and Clean Static Area.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
