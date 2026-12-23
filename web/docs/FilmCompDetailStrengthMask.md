# Detail Strength Mask

**Detail Strength Mask** generates a per-pixel strength map for face/detail refinement (such as full strength on the head with a gentler mouth weight, or only a band across the eyes and glasses), with optional `temporal_smooth` to clean up isolated SAM 3 dropouts. *(Example [05](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person))*

## Inputs

- **head** (MASK). Head or face mask at the crop's size (SAM3 'head' or 'face' on the crop).
- **mouth** (MASK, optional). Mouth mask at the crop's size (SAM3 'mouth' on the crop).
- **head_strength** (FLOAT, default `1.0`). Strength over the head (1 = fully regenerated).
- **mouth_strength** (FLOAT, default `0.35`). 0 keeps the mouth exactly as rendered; 1 refines it like the rest of the face.
- **grow** (FLOAT, default `0.08`). Head mask growth as a fraction of the crop's short side (hair, ears, beard).
- **mouth_grow** (FLOAT, default `0.03`). Mouth mask growth as a fraction of the crop's short side (lips, chin motion).
- **region** (COMBO, default `head`). eyes band: refine only a horizontal band of the head across the eyes and glasses (below the brows to below the frames), at head_strength; the rest stays as rendered. For fixing glasses or eyes without touching the mouth and brows.
- **temporal_smooth** (INT, default `0`). Frame window for temporal smoothing (0 = off, 5 = 5-frame median + soft temporal feather). Removes isolated single- or two-frame SAM 3 dropouts (ears on profile turns, passing snow or hands) and softens mask entry/exit.

## Outputs

- **strength** (MASK). Per-pixel refine strength (0 keeps, 1 regenerates).

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
