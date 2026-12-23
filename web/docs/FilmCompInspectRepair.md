# Inspect Repair

Connect the edit `mask` and press **Run**. **Mask only** shows the soft matte in grayscale. The readout tracks its share of the frame as you scrub. Add the inputs below for more checks, or try [Example 14](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#14-inspect-a-repair) with a deliberately tight export mask.

| What to connect | What to look for |
| --- | --- |
| `original` or `repaired` | **Overlay** tints the selected area yellow on the image. With both connected, the repair is the backdrop. Hold **A** to see the original. |
| Both images | **Vertical wipe**, **Side by side** and **Difference** compare before and after. Pink in **Overlay** marks changed pixels outside the mask. |
| `coverage` | Connect the area you plan to send to **Write Video**. Its turquoise outline becomes the boundary for the pink warnings. The node checks the mask against coverage even without images. With both images it also checks changed pixels. Each outside pixel counts once. |
| `valid` from **Temporal Clean Plate** | Red marks missing or partly recovered background anywhere in the frame where `valid` is below `0.99`. Stripes mark pixels that also fall outside the boundary and trigger a pink warning. |

Use **Edges** to see the outlines without the fill or warnings. The yellow line follows the mask at 50% opacity. **Mask only** and **Coverage only** show the feathering. The area percentages and outside checks count pixels above 1% opacity so they include soft edges beyond the yellow line.

**Next flag** and the previous flag button wrap through the selected range. They stop on gaps, outside pixels, empty masks and abrupt changes in mask area. An **Area jump** means the mask more than doubled or fell below half its previous size between two adjacent nonempty frames. An empty mask can be correct when a subject leaves the shot.

Choose **Flags only** to isolate red and pink pixels on black. **Focus** zooms to those pixels, or to the mask if there are none. Double-click to fit the frame again. The [Compare Video playback and zoom shortcuts](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#compare-video) work here too. The `report` lists affected frame ranges. The node leaves the repair untouched and stores previews in ComfyUI's temporary directory.

**Check alignment first.** Use the same resolution, frame timing and camera coordinates for every input. For a stabilized mask, compare the stabilized images before restoring the camera move. One still holds for the shot. Animated inputs must cover the selected range. A longer mask track can extend past the render.

**If the whole frame turns pink**, check the two images before applying grain or a full-frame grade. By default a change greater than 2 levels in any RGB channel counts, on a 0–255 scale. Alpha is ignored. Adjust `change_threshold` to ignore small differences. If the repair includes a shadow or background cleanup, include that area in `coverage` too.

Set `fps` for playback. Advanced `start_frame` counts from zero in the input batch, and the check starts at frame 0 if it is past the end. A `frame_count` of `0` checks the rest. Set `max_width` to limit preview size or leave it at `0` for full detail. Counts use the input pixels before resizing or converting to an 8-bit preview. Set `enabled` to false to skip the inspection and its input branches.

## Inputs

- **mask** (MASK). The edit area. A still mask holds for the entire shot.
- **original** (IMAGE, optional). Before the repair. Connect both image inputs to detect changed pixels outside the mask or coverage.
- **repaired** (IMAGE, optional). After the repair, in the same coordinates. Use this alone to preview the mask over your work.
- **coverage** (MASK, optional). Optional export area. Check for mask or changed pixels outside this boundary. Use the same canvas as the images.
- **valid** (MASK, optional). From Temporal Clean Plate. Values below 0.99 mark missing or partly recovered background.
- **fps** (FLOAT, default `24.0`). Preview playback rate.
- **change_threshold** (INT, default `2`). Flag changes outside the boundary above this many 8-bit levels in any RGB channel.
- **start_frame** (INT, default `0`). First frame to check, from zero. Past the end of a short clip, the check starts at frame 0.
- **frame_count** (INT, default `0`). 0 checks all remaining frames.
- **max_width** (INT, default `0`). Limit temporary preview width. Measurements always use the input resolution. 0 keeps the original size.
- **enabled** (BOOLEAN, optional). Disable inspection to skip all preview inputs.

## Outputs

- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
