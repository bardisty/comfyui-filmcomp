# Shadow Extract

**Shadow Extract** estimates the fraction of light blocked by a cast shadow in an sRGB render. Feed it a tracked shadow mask and exclude the foreground subject. The sampling radius should reach lit ground of the same material. Increase softness if rendered texture appears in the density mask. A fully occluded neighborhood has no lighting reference and contributes no shadow. *(Example [16](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#16-transfer-a-cast-shadow))*

## Inputs

- **render** (IMAGE). The frames whose shadow to measure, such as an H3 render of the new person.
- **shadow_mask** (MASK). Where the shadow falls. A loose mask is fine (SAM 3 'shadow').
- **exclude_mask** (MASK, optional). Foreground, including shoes and legs.
- **radius** (INT, default `40`). Distance in pixels to sample lit ground. Reach beyond the shadow.
- **softness** (FLOAT, default `1.5`). Suppress rendered texture and soften the edge in pixels.

## Outputs

- **density** (MASK). 0 preserves light, 1 blocks all light.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
