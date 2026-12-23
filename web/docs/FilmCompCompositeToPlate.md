# Composite to Source Resolution

**Composite to Source Resolution** puts a finished proxy replacement back on the original full-size plate. Connect the proxy after Restore Camera Move, its camera track and the stabilized cleanup coverage. Include any ground edits in that mask. The plate and proxy must share framing and timing. To recover detail, also connect the decoded crop before Paste Crop, its tracking box and the stabilized blend mask after holdouts. Use this with a crop pasted at its original tracked coordinates. A second alignment or scale adjustment will move the blend away from the crop. The node keeps the proxy's tone and restores fine detail from the crop. Pixels outside the feathered coverage stay on the source plate.

## Inputs

- **plate** (IMAGE). Original full-size film, same frame range and framing as the proxy.
- **finished** (IMAGE). Finished proxy after Restore Camera Move.
- **track** (FILMCOMP_CAMERA_TRACK). The track used to stabilize the proxy.
- **coverage** (MASK). Stabilized replacement and cleanup coverage, including any ground edits.
- **crop** (IMAGE, optional). Decoded high-resolution crop before Paste Crop.
- **box** (STRING, optional). Tracking box used by Paste Crop.
- **detail_mask** (MASK, optional). Final stabilized paste mask, including holdouts.
- **use_detail** (BOOLEAN, on by default). Disable to skip the crop branch.

## Outputs

- **frames** (IMAGE). The full-size film with the finished area on it.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
