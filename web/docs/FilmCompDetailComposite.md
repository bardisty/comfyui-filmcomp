# Detail Composite

**Detail Composite** (`FilmComp/Composite`) transfers fine luminance detail while preserving the base image's color, broad shading, and silhouette. Preview `weight` through **Mask to Image**. Black preserves the base. Brighter areas show how much the refinement contributes, even when both images have identical texture. See [09](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#09-advanced-character-replacement-with-minimax-h3).

Both **Replacement Composite** and **Detail Composite** accept `holdout_frames`. Enter frames and inclusive ranges counted from zero, such as `12, 47-55, 96-105`, to preserve the original input, or leave the field empty for a continuous blend. `holdout_fade` adds transition frames outside each range. **Replacement Composite** sets the matte to zero during a holdout. For a face pass, use the body composite as the original so turns retain the actor's hat and hair.

## Inputs

- **original** (IMAGE). Composite before refinement, with the outline to keep.
- **refined** (IMAGE). Refined frames pasted back into the same coordinates.
- **mask** (MASK). Region covered by the pasted refinement.
- **limit_mask** (MASK, optional). Original subject matte. Intersected before inset.
- **strength** (FLOAT, default `0.85`). Maximum fraction of original fine detail replaced.
- **radius** (FLOAT, default `1.6`). Gaussian separation radius in pixels. Smaller transfers finer texture only.
- **inset** (INT, default `6`). Protect this many pixels inside the matte before feathering inward.
- **edge_protection** (FLOAT, default `1.0`). Reject contours that disagree in position, direction or contrast.
- **motion_protection** (FLOAT, default `0.75`). Reduce transfer where neighboring base frames change rapidly. Use zero for unrelated stills.
- **face_mask** (MASK, optional). Visible face in original frame coordinates. Empty frames retain the original.
- **holdout_frames** (STRING, empty by default). Frames to leave untouched, counted from 0, for example 10-18, 25.
- **holdout_fade** (INT, default `2`). Transition frames outside each protected range.

## Outputs

- **composite** (IMAGE). The original with the finer detail blended in.
- **weight** (MASK). Actual blend weight. Black preserves the base.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
