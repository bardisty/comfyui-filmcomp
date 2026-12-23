# Adapting Example 09 to a new character

[Back to Example 09 and its requirements](../README.md#09-advanced-character-replacement-with-minimax-h3) &emsp; [Watch the finished composite](images/santa_filmcomp.mp4)

The numbers below refer to groups on the canvas. The included prompts fit only the dancer and Santa. For another shot or character, [choose who writes the prompts](../README.md#09-advanced-character-replacement-with-minimax-h3). Qwen3-VL keeps your footage on your machine. Claude receives images from it and charges for each prompt.

## Try another shot

1. In 01, load one short, continuous take at a constant frame rate. A mostly static background with small camera shifts works best. MiniMax H3 needs 24 fps, so convert other clips first. Connect **Load Video**, MiniMax H3 Pro's **Video to 24 fps** and **Save Video** in a new workflow, then load the saved copy here.
2. Replace the sentence in **Change the character here**. For example, “Turn the man leaning on the tree into a park ranger.”
3. Pick a clear reference frame, counting from zero. This sets the camera reference, repaint, swap pin, head reference and comparison frame.
4. Turn off **Replace ground and shadow** and **Use face exclusions** until you've adapted the ground matte in 09 and the frame ranges in 13. Set **Match monochrome print** independently for your footage.
5. Name your files in `filename_prefix`, on the red export node in 16 or at the bottom of the **Parameters** tab. The template writes to `ComfyUI/output/h3_pro_examples/`.

## Working resolution and delivery

- **Working resolution** sets the short edge during decode. At the default 720p, 16:9 footage at 1080p or UHD becomes 1280x720 for tracking, generation and previews. Several frame batches share memory, so try 480p or a shorter take if memory is tight.
- `prevent_upscaling` keeps smaller clips at their original size. The dancer stays at 640x480.
- `deliver_at_source_resolution` needs `source` and `coverage` on the writer, as in this example. It makes the writer reread larger originals one frame at a time for the master and review copy. The original background stays intact outside the replacement, cleanup and enabled ground mask. Generated regions retain working-size detail. Keep the source available until both files finish writing. Turn this setting off for working-size exports.

## Follow the shot through the workflow

Read across each row. A name beside an input or output, such as `PLATE`, is a hidden link, usually to another section. Hover over it to see the wire.

- **02 to 06** track the performer, stabilize the plate, repaint one frame and write the swap prompt from the footage and repaint. Check the removal mask and the raw render.
- **07 to 09** align the render and reconstruct exposed background with **Temporal Clean Plate**. The 1949 lawn in 09 replaces the dancer's cast shadow with Santa's. With the blend off, check the original ground for leftover shadows.
- **10 to 14** track the head and refine the face before blur and grain.
- **15 to 16** restore camera motion, match blur and grain inside the replacement mask and export with sound. **Match monochrome print** applies monochrome print matching across the shot.

## Inspect the composite and face pass

Select a muted green player and press `Ctrl+M` to enable it.

| Section | What to inspect |
| --- | --- |
| **08a** | Watch the clean plate without the character. Compare the yellow cleanup and figure overlays. Cleanup follows the original performer and can extend beyond the replacement. |
| **10a** | Check the yellow head and face overlays, the moving crop and the grayscale refinement strength. |
| **12a** | Play the raw hi-res crop alone or compare the original crop on the left with the hi-res result on the right. The synchronized view uses extra memory. |
| **13a** | Watch the shot before finishing and inspect the blend weight. Black preserves the base composite. |
| **14** | Compare the same reference frame before (A) and after (B) face refinement, before blur and grain. |

## If A and B look identical

- Check **Refine face** in 01. Turning it off skips face tracking, the close-up prompt and the hi-res pass even with previews enabled. The swap prompt still runs and the preview shows the base composite.
- Check the tracks in 10. The whole head guides the crop and the visible face guides the blend. If the tracker picks a bystander, set **Head** to four objects. The mask intersection filters out heads outside the replacement.
- Check **Face exclusions / frame ranges** in 13. The dancer preset skips five back-facing turns. Excluded frames and empty face mattes keep the base composite.
- Check the `weight` output on **Detail Composite** at playback speed. It transfers fine luminance detail only where the face, pasted region and figure overlap. On small faces, the inset can leave little usable area.
