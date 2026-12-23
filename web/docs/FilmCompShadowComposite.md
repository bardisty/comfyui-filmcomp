# Shadow Composite

**Shadow Composite** applies that density to an sRGB plate in linear light. At strength 1, a density of 0.6 leaves 40% of the original light. Feed a clean background directly, or connect the old shadow's removal mask together with **Temporal Clean Plate** and its **valid** output. Grow the clean plate a few pixels beyond the repair feather. Pixels with zero validity keep their source content before relighting. Check for residual shadows during long holds and extend the temporal search if needed. Raise **tint** for blue skylight in an outdoor shadow. It shifts the color and leaves the overall darkness almost unchanged. `1` matches a real shadow measured under a clear desert sky, and the default `0` is neutral. *(Example [16](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#16-transfer-a-cast-shadow))*

## Inputs

- **original** (IMAGE). sRGB footage or an already clean background.
- **density** (MASK). Light loss from Shadow Extract.
- **remove_mask** (MASK, optional). Area to restore, including the old shadow.
- **clean_plate** (IMAGE, optional). Temporal Clean Plate with the old shadow removed.
- **valid** (MASK, optional). Temporal Clean Plate validity. Unseen areas keep the source.
- **strength** (FLOAT, default `1.0`). How dark the shadow gets. 1 keeps the measured light loss. 0 adds no shadow.
- **feather** (FLOAT, default `1.5`). Softness of the repair edge. Grow the clean plate beyond this edge.
- **tint** (FLOAT, default `0.0`). Blue skylight in the shadow. 0 is neutral gray. 1 matches a real shadow under a clear desert sky. Leave it at 0 indoors or under clouds.

## Outputs

- **shadowed_plate** (IMAGE). The footage with the new shadow, for the background of Replacement Composite.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
