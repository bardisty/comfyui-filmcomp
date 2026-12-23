# Stabilize

**Stabilize** warps frames and an optional mask onto the reference frame to lock the camera down, adding canvas margins by default so no frame edges get clipped. *(Examples [01](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#01-remove-traffic-from-a-film-shot), [06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot))*

## Inputs

- **frames** (IMAGE). The shot the track was measured on.
- **track** (FILMCOMP_CAMERA_TRACK). From Track Camera.
- **mask** (MASK, optional). A mask in the shot's own frame (one or one per frame), e.g. the region to regenerate. It is warped the same way.
- **mask_mode** (COMBO, default `all frames combined`). all frames combined: one mask that covers the warped mask of every frame (for a model that takes one region for the whole shot). per frame: one warped mask per frame.
- **mark_unseen** (BOOLEAN, on by default). Add the areas the camera didn't see to the mask, at full strength.
- **canvas** (COMBO, default `add margins so every frame fits`). add margins: a canvas big enough for every frame (needed when the region reaches the edge of the picture). same size: the reference frame only; the parts of other frames that fall outside it are lost.

## Outputs

- **frames** (IMAGE). The shot held still on the canvas.
- **mask** (MASK). The mask input warped onto the canvas (all frames combined or per frame, see mask_mode).
- **unseen** (MASK). Per frame, where the canvas is outside the picture (1 = no picture there).
- **offset_x** (INT). Where the original frame's left edge sits on the canvas: add it to an x of the original frame.
- **offset_y** (INT). Where the original frame's top edge sits on the canvas: add it to a y of the original frame.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
