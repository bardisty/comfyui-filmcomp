# Paste Crop

**Paste Crop** scales a processed crop back into its box, drops padding frames, and maps an optional crop-space mask back into frame space for blending. *(Examples [05](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person), [06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot))*

## Inputs

- **frames** (IMAGE). The frames the box was cut from (on a stabilized canvas, the canvas).
- **crop** (IMAGE). The processed crop, at any size; padding frames are dropped.
- **box** (STRING). The box output of the crop node.
- **mask** (MASK, optional). A mask at the crop's size (one or one per frame). It doesn't limit the paste: it is put back in frame space as the mask output, zero outside the box, to blend the paste with.

## Outputs

- **frames** (IMAGE). The frames with the crop pasted back.
- **mask** (MASK). The mask input put back in the frames, zero outside the box.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
