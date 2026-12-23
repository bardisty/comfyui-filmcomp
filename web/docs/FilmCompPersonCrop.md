# Person Crop

**Person Crop** follows a tracked person with a smoothed box and scales the crop to a canvas and frame grid for your video model. *(Example [05](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person))*

Choose the frame count rule in `frame_grid`. **Person Crop** and **Crop a Fixed Box** default to MiniMax H3 (17k+5). **Inpaint Crop** defaults to VOID (8k−3). All three also offer Wan / Hunyuan (4k+1), LTX (8k+1), or no padding.

Person Crop and Inpaint Crop size the canvas from `short_edge`. Its sides are multiples of 32, and its area is at most 1.75 times the short edge squared, so a box wider than 1.75:1, 16:9 included, can get a shorter short edge. A 16:9 box gets 1344x768 at 768 (MiniMax H3's size), 832x480 at 480 (Wan's 480p size) and 672x384 at 384 (VOID's). The 32 px sides also fit models on a 16 px grid, such as Wan, or a 32 px grid, such as LTX.

## Inputs

- **frames** (IMAGE). The composite (person already replaced).
- **original** (IMAGE, optional). The untouched footage; the difference finds the person.
- **mask** (MASK, optional). Person mask (e.g. SAM3). With the original too, only the parts that changed are kept, so other people the detector finds are ignored.
- **focus** (COMBO, default `upper body`). Part of the person the box covers: the head and torso give a wide shot's small face far more pixels than the whole body can.
- **margin** (FLOAT, default `0.25`). Extra box size around the person, as a fraction of the box.
- **short_edge** (INT, default `768`). Canvas short edge. Sides are multiples of 32 and the area is at most 1.75x the short edge squared: a 16:9 box gets 1344x768 at 768 (H3's size) or 832x480 at 480 (Wan's).
- **follow** (BOOLEAN, on by default). Move the box with the person (fixed size, smoothed center) instead of one box covering everywhere they go: much tighter when they move around.
- **single_object** (BOOLEAN, on by default). Follow one object only: each frame keeps the mask piece that continues the previous frame's (the detector may also pick up e.g. a bottle raised to the face, which would drag the box off the head).
- **threshold** (FLOAT, default `0.06`). Difference (0-1) that counts as changed, after a light blur.
- **frame_grid** (COMBO, default `MiniMax H3 (17k+5)`). The video model's frame-count rule: the clip is padded to the next valid length by repeating the last frame. Paste Crop drops the padding again.

## Outputs

- **crop** (IMAGE). The crop at the canvas size, padded for the model.
- **mask** (MASK). The person in the frames (not in the crop), limited to the box.
- **box** (STRING). Where the crop came from, for Paste Crop and Crop With Box.
- **width** (INT). Canvas width of the crop, for the model.
- **height** (INT). Canvas height of the crop, for the model.
- **length** (INT). Frame count padded for the model; Paste Crop drops the padding.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
