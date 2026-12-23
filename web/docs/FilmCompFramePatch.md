# Frame Patch

**Frame Patch** (`FilmComp/Plate`) copies a small region from an aligned donor frame to one target frame. Enter zero-based frame numbers and a convex polygon of pixel pairs in perimeter order. Feathering extends to both sides of the boundary. Check for moving objects and parallax, especially after changing framing or timing. If a frame number is past the end, or the polygon is off the frame, the shot comes back unchanged and the report says why.

## Inputs

- **images** (IMAGE). The shot with one damaged frame.
- **target** (INT, default `1`). The frame to repair, counted from 0.
- **donor** (INT, default `0`). The frame to copy from, counted from 0. Choose a neighbor that shows the area clean.
- **polygon** (STRING, default `10,10 50,10 50,50 10,50`). Convex outline in pixel coordinates. Enter x,y pairs in perimeter order.
- **feather** (FLOAT, default `3.0`). Transition width in pixels centered on the outline.

## Outputs

- **images** (IMAGE). The shot with the target frame repaired.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
