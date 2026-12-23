# Inpaint Crop (for video inpainting)

**Inpaint Crop (for video inpainting)** crops around a subject and removal mask at the model's native resolution (such as VOID at 672×384) so the fill stays sharp. It boxes one object by default. Turn off `single_object` to box every piece of the mask.

Choose the frame count rule in `frame_grid`. **Person Crop** and **Crop a Fixed Box** default to MiniMax H3 (17k+5). **Inpaint Crop** defaults to VOID (8k−3). All three also offer Wan / Hunyuan (4k+1), LTX (8k+1), or no padding.

Person Crop and Inpaint Crop size the canvas from `short_edge`. Its sides are multiples of 32, and its area is at most 1.75 times the short edge squared, so a box wider than 1.75:1, 16:9 included, can get a shorter short edge. A 16:9 box gets 1344x768 at 768 (MiniMax H3's size), 832x480 at 480 (Wan's 480p size) and 672x384 at 384 (VOID's). The 32 px sides also fit models on a 16 px grid, such as Wan, or a 32 px grid, such as LTX.

## Inputs

- **frames** (IMAGE). The source footage.
- **mask** (MASK). The person to remove.
- **props_mask** (MASK, optional). Things they hold or wear, removed too.
- **grow** (INT, default `16`). Pixels the removal mask is grown at full resolution (hair, soft edges).
- **focus** (COMBO, default `upper body`). The part of the person the box covers; smaller = sharper fill.
- **margin** (FLOAT, default `0.3`). Extra box size around the person, as a fraction of the box.
- **short_edge** (INT, default `384`). Canvas short edge. Sides are multiples of 32 and the area is at most 1.75x the short edge squared: a 16:9 box gets 672x384 at 384 (VOID's native size).
- **follow** (BOOLEAN, on by default). Box follows the person (else one box for the shot).
- **single_object** (BOOLEAN, on by default). Box one object only: each frame keeps the mask piece that continues the previous frame's. Turn off to box every piece of the mask (e.g. two people far apart): the box can get much larger, so the fill is softer.
- **frame_grid** (COMBO, default `VOID (8k-3)`). The video model's frame-count rule: the clip is padded to the next valid length by repeating the last frame. Paste Crop drops the padding again.

## Outputs

- **crop** (IMAGE). The crop at the canvas size, padded for the model.
- **crop_mask** (MASK). The mask cut and scaled the same way as the crop.
- **box** (STRING). Where the crop came from, for Paste Crop and Crop With Box.
- **valid** (MASK). Where the crop covers the frames: blend the pasted clean plate inside it.
- **width** (INT). Canvas width of the crop, for the model.
- **height** (INT). Canvas height of the crop, for the model.
- **length** (INT). Frame count padded for the model; Paste Crop drops the padding.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
