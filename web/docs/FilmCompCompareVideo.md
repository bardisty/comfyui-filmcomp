# Compare Video

Connect the **before** and **after** `IMAGE` batches to **A** and **B**. Set `fps` to the shot's frame rate and press **Run**. For a grain check in [Example 03](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#03-finish-a-generated-shot), connect **Match Motion Blur** to **A** and **Film Grain Match** to **B**. This isolates the grain pass.

<img src="https://raw.githubusercontent.com/bardisty/comfyui-filmcomp/main/docs/images/compare_video.png" width="600" alt="Compare Video showing frame 15 from Example 08’s film on the left and replacement render on the right, separated by a vertical yellow line.">

| To check | Try this |
| --- | --- |
| Motion and timing | Play or scrub both clips together. Click the picture, then use **Space** to pause or play and **←** / **→** to step. With **Shift** the arrows move 10 frames. **Home** and **End** jump to the first and last frame. The counter shows the current and last frame numbers in the selected range. In [Example 10](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#10-reuse-a-film-profile), `50 / 61` means the first of 12 pairs, starting at frame 50 of the input batches. |
| An edge or color change | Drag the yellow line in **Vertical wipe** or **Horizontal wipe**. Switch to **Side by side**, **A only** or **B only**. Hold **A** on the keyboard or press **Hold A** to see the original until you release it. |
| Grain and sharpness | Choose **100%** for one preview pixel per screen pixel. Click the picture, then turn the wheel to zoom at the pointer. Or use **Zoom to region** beside the zoom menu and drag a box. **Shift-drag** pans both views. Double-click or press **0** to fit the whole frame. |
| Small changes | Choose **Difference**. Matching RGB values appear black. Raise the gain from **1×** up to **32×** to brighten the absolute difference in each channel. |
| Where an edit stops | Connect a `mask` before running. Toggle **Mask** to tint the selected area yellow. A single mask holds for the shot. A moving mask needs a frame for each source frame through the end of the comparison. |

<details>
<summary>Read the difference view in Example 03</summary>

Here **A** is the original render and **B** is the finished ProRes master. At **4×** gain the bright outlines show where the passes changed the grille and windshield edges. Look at the fine speckles on the hood to see the added grain. Step forward to check that it moves.

<img src="https://raw.githubusercontent.com/bardisty/comfyui-filmcomp/main/docs/images/compare_difference.png" width="630" alt="Frame 50 at 100% zoom and 4× difference gain, with bright edges on the grille and fine grain on the hood.">

</details>

**Frame alignment.** The inputs can differ in size, such as a 480p render against its 1080p upscale. The viewer shows the larger one at its own size and upscales the other to match. The aspect ratios must agree to within 5%, so crop a clip if its framing differs. The viewer pairs frames by index, so trim and align the clips first. A single image stays fixed against a moving clip. Two videos play to the end of the shorter one. If `start_frame` is past the end, the preview starts at frame 0 and says so under the picture. Playback is silent.

**The saved view.** The mode, gain, and zoom are saved with the workflow, and changing them doesn't run the node again. If you undo an edit or switch to another workflow tab and back, the last preview is still there.

**Temporary previews.** Compare Video and Inspect Repair each keep the last successful preview for an open viewer. A new preview replaces the old files only after every frame has been written. FilmComp keeps up to 64 viewer entries per ComfyUI session and retires the least recently used first. If a preview expires or the temp folder is cleared, press **Run** to rebuild it.

**Disk space and playback speed.** Each pair shares one temporary PNG in ComfyUI's temp folder. The viewer rounds clipped RGB values to 8 bits, ignores alpha and keeps the larger input's dimensions by default. Full-resolution pairs can take substantial disk space and play slowly over a network. In the advanced controls, set `start_frame` and `frame_count` to inspect a short passage, or reduce `max_width` for playback. A count of `0` includes every remaining pair and a width of `0` preserves the original size. Connect a false Boolean to `enabled` to skip the comparison.

## Inputs

- **A** (IMAGE). Before. A single image holds for every frame.
- **B** (IMAGE). After. Match A's timing. A different size is scaled to the larger clip.
- **mask** (MASK, optional). Optional yellow overlay. One mask or one per frame, aligned with the inputs.
- **fps** (FLOAT, default `24.0`). Shared playback rate.
- **start_frame** (INT, default `0`). First frame to compare, from zero. Past the end of a short clip, the preview starts at frame 0.
- **frame_count** (INT, default `0`). Compare this many frames, or 0 for all remaining pairs.
- **max_width** (INT, default `0`). 0 keeps native pixels. A smaller width reduces disk use and playback bandwidth.
- **enabled** (BOOLEAN, optional). When off, skip both image branches and the mask.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
