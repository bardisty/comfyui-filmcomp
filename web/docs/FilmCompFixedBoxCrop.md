# Crop a Fixed Box

**Crop a Fixed Box** crops a fixed rectangle, with an optional region mask, and pads the frame count to the model's grid. Type the box, or set `box_from` to `mask` to fit one box around the mask in every frame, with a `margin`. That box takes the shape of your `width` and `height`, so nothing is stretched. Tiny specks of the mask are ignored and listed in the report. *(Example [06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot))*

Choose the frame count rule in `frame_grid`. **Person Crop** and **Crop a Fixed Box** default to MiniMax H3 (17k+5). **Inpaint Crop** defaults to VOID (8k−3). All three also offer Wan / Hunyuan (4k+1), LTX (8k+1), or no padding.

## Inputs

- **frames** (IMAGE). The footage, or a stabilized canvas.
- **mask** (MASK, optional). Region mask at the footage's size (one frame or one per frame), e.g. a strength map: 1 = regenerate, 0 = keep.
- **x** (INT, default `0`). Left edge of the box in the footage, px.
- **y** (INT, default `0`). Top edge of the box in the footage, px.
- **w** (INT, default `768`). Box width in the footage, px.
- **h** (INT, default `768`). Box height in the footage, px.
- **width** (INT, default `768`). Canvas width (multiple of 32).
- **height** (INT, default `768`). Canvas height (multiple of 32).
- **frame_grid** (COMBO, default `MiniMax H3 (17k+5)`). The video model's frame-count rule: the clip is padded to the next valid length by repeating the last frame. Paste Crop drops the padding again.
- **box_from** (COMBO, default `numbers`). numbers: the box is x, y, w and h. mask: one box around the mask in every frame, in the shape of the canvas, so nothing is stretched. x, y, w and h are then ignored.
- **margin** (FLOAT, default `0.25`). box_from mask: extra box size around the mask, as a fraction of its size.

## Outputs

- **crop** (IMAGE). The crop at the canvas size, padded for the model.
- **crop_mask** (MASK). The mask cut and scaled the same way as the crop.
- **box** (STRING). Where the crop came from, for Paste Crop and Crop With Box.
- **width** (INT). Canvas width of the crop, for the model.
- **height** (INT). Canvas height of the crop, for the model.
- **length** (INT). Frame count padded for the model; Paste Crop drops the padding.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
