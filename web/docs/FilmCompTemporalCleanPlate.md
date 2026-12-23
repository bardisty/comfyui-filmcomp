# Temporal Clean Plate

**Temporal Clean Plate** rebuilds the real background behind a removed person from neighboring frames. Connect `gaps` to an inpainting model to fill what no other frame shows. Use `moving` for pans or tracking shots that need optical flow. On a tripod or stabilized shot, use `locked off` to enable three optional controls. **subpixel_align** corrects small background translations before averaging donor frames. **luma_match** adjusts brightness from the visible background around the repair. **edge_feather** blends outside the full removal area, including **grow**, so the performer stays covered wherever a donor is available. The **cleanup** mask shows how much came from other frames. The **valid** mask also includes untouched background. *(Example [04](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#04-remove-a-person-and-their-cast-shadow))*

## Inputs

- **original** (IMAGE). The source footage.
- **remove_mask** (MASK). The person to remove (e.g. Pick Tracked Person's mask).
- **props_mask** (MASK, optional). Things they hold or wear, removed too.
- **exclude_mask** (MASK, optional). Other people: their pixels are never used as background.
- **grow** (INT, default `24`). Pixels around the person that are filled (covers flyaway hair and the soft edge).
- **frames_averaged** (INT, default `3`). Each pixel averages this many of the nearest frames where it is visible (fresh grain is added back), so a long hold doesn't show frozen grain.
- **seed** (INT, default `0`). Seed of the grain added back to averaged pixels.
- **camera** (COMBO, default `locked off`). locked off: for a camera on a tripod, or a stabilized shot. moving: for pans and tracking shots. Each covered pixel is followed along the background's motion (optical flow) into the frames before and after until the person no longer covers it there. Background the person never uncovers within search_frames keeps the original (valid = 0 there); background other frames show only at the edge of their view, or through an unsure motion match, is blended with it (valid between 0 and 1).
- **search_frames** (INT, default `24`). camera: moving. How many frames before and after are searched for each covered pixel. Further is less exact (the background's motion is followed frame by frame).
- **edge_feather** (INT, default `0`). Locked off: feather this many pixels outside the fully removed area.
- **luma_match** (FLOAT, default `0.0`). Locked off: match donor brightness to visible background near the join.
- **subpixel_align** (BOOLEAN, off by default). Locked off: correct small residual translations on stabilized film.

## Outputs

- **clean_plate** (IMAGE). The footage with the person replaced by background from other frames.
- **valid** (MASK). Inside the removal area: 1 where the plate is background from other frames, 0 where it kept the original (the person is still there), and in between where camera: moving blended the two. Outside it: 1, where the original is kept and has no one to remove.
- **cleanup** (MASK). How much of each pixel comes from other frames (0 to 1): valid inside the removal area, 0 outside it except for the edge_feather ring (camera: locked off).
- **gaps** (MASK). What still needs filling, for an inpainting model: 1 where valid is below 0.99, 0 elsewhere.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
