# Mask Present

**Mask Present** checks whether a mask covers an area large enough to refine across at least `min_frames` frames, so a core **If/Else Switch** can skip a person or head pass cleanly when nobody is in the shot.

## Inputs

- **mask** (MASK). Single mask or per-frame masks, e.g. from SAM3 Track to Mask.
- **min_size** (FLOAT, default `0.04`). Minimum box short side as a fraction of the frame's short side (0.04 is about 46 px at 1152p, or 92 px at 4K). Masks smaller than this count as absent, skipping specks and distant figures too small to refine. 0 accepts any non-empty mask.
- **min_frames** (INT, default `1`). At least this many frames must have a mask meeting min_size.
- **threshold** (FLOAT, default `0.5`). Mask value that counts as foreground (matches Person Crop's 0.5).

## Outputs

- **found** (BOOLEAN). True when at least min_frames frames meet min_size.
- **frames** (INT). Number of frames where the mask met min_size.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
