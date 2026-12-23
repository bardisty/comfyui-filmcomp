# Pick Tracked Person

**Pick Tracked Person** extracts a single subject from a multi-person SAM 3 video track by selecting the object with the highest overlap against a reference mask. *(Examples [05](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person), [08](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#08-composite-a-replacement-render))*

## Inputs

- **track_data** (SAM3_TRACK_DATA). From SAM3 Video Track on the render.
- **reference** (MASK). Where the person should be (the original person's mask).
- **grow_reference** (INT, default `24`). Pixels the reference is grown before measuring overlap.

## Outputs

- **mask** (MASK). The picked object, per frame.
- **others** (MASK). Everyone else the track found.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
