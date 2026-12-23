# Restore Camera Move

**Restore Camera Move** applies the inverse track to put the original camera motion back. *(Examples [01](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#01-remove-traffic-from-a-film-shot), [06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot))*

## Inputs

- **frames** (IMAGE). Stabilized frames, or the moving render when render_track is connected.
- **track** (FILMCOMP_CAMERA_TRACK). The same track that stabilized the frames.
- **mask** (MASK, optional). Mask in the input frames' coordinates (one or per frame).
- **render_track** (FILMCOMP_CAMERA_TRACK, optional). Track measured on the moving render. Set both tracks to the same explicit reference frame where the insert lines up. Track rigid features only.

## Outputs

- **frames** (IMAGE). The frames with the camera move put back.
- **mask** (MASK). The mask input moved back with the camera.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
