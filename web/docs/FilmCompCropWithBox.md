# Crop With Box

**Crop With Box** reuses a box from another crop node to cut matching crops from reference stills, auxiliary clips, or masks, padding clips the way that node did. Connect `images`, `mask`, or both. *(Example [05](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person))*

## Inputs

- **box** (STRING). The box output of a crop node.
- **index** (INT, default `0`). Frame of the shot a single image or mask comes from.
- **width** (INT). Output width, usually the crop node's width.
- **height** (INT). Output height, usually the crop node's height.
- **images** (IMAGE, optional). A single image or a clip of the same shot, at any size.
- **mask** (MASK, optional). A single mask or one per frame of the same shot, at any size. It works with or without images.

## Outputs

- **images** (IMAGE). The cropped images. Black without an images input.
- **mask** (MASK). The cropped mask. Empty without a mask input.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
