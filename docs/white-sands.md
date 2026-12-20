# Removing a person and shadow at White Sands

[Back to Example 04](../README.md#04-remove-a-person-and-their-cast-shadow) &emsp; [VOID workflow](../README.md#04b-fill-the-gaps-with-void)

The walker casts a long shadow over a ridge. FilmComp's **Temporal Clean Plate** recovers 74% of the masked area from other frames. The benchmark compares two ways to fill the gaps and measures how closely each repair matches the ridge when it comes back into view.

## ProPainter and VOID

Both workflows removed the walker and shadow. **FilmComp + ProPainter took about a third of the time** and preserved the ridge about as well as FilmComp + VOID. Lower ridge error means a closer match to the original footage.

| # | Workflow | Time | Peak GPU memory | Ridge error ↓ |
| --- | --- | ---: | ---: | ---: |
| 04 | FilmComp + ProPainter | 48 s | 8.8 GiB | 0.47 |
| 04b | FilmComp + VOID, pass 1 | 146 s | 15.1 GiB | 0.54 |

**Compare the ridge and shrubs from top to bottom.** The top row fills the entire mask. The bottom row uses **Temporal Clean Plate** first. All four runs start with the same person and shadow masks, grown by 42 pixels.

![Matching crops of the White Sands repair. ProPainter is on the left and VOID on the right. Both preserve more of the ridge and shrubs with FilmComp in the bottom row.](images/example_shadow_four_way.webp)

## How the benchmark works

The timing table reports one run per workflow in ComfyUI 0.49.3 on an RTX 5080 with 16 GiB of VRAM. Both runs tracked the person and shadow across 60 frames, built the plate, filled at 640×360 and wrote a 1600×900 ProRes master and H.264 review copy. Only the SAM checkpoint and its two text prompts were cached. Peak memory is total GPU memory in use, sampled every 0.6 seconds.

VOID used 30 steps, CFG 6 and seed 43. A repeat with the VOID models and prompts cached took **134 s**. With pass 1 cached, refinement and export took **112 s** and ridge error changed from 0.54 to 0.55.

As the walker moves, the ridge comes into view. For each ridge pixel covered by the grown mask, the benchmark compares its repaired brightness with its average brightness in frames where it was clear. Every run uses the same locations, each visible in at least four frames. **Ridge error** is the mean absolute difference in 8-bit luma levels. The score excludes the sand that stayed in shadow throughout the shot.

| Inpainting without the clean plate | Mask | Ridge error ↓ |
| --- | --- | ---: |
| ProPainter | Person and shadow, grown 42 px | 2.21 |
| VOID, pass 1 | Person and shadow, grown 42 px | 1.79 |
| VOID, pass 1 | Person and shadow, no growth | 1.41 |
| VOID, pass 1 | Person only, no growth | 1.43 |

VOID removed the long shadow even with just the person mask. A separate timing run of that setup took **120 s** and peaked at **14.5 GiB**. It tracked one subject and saved only a 640×360 MP4, so its time is not directly comparable to the two master exports. The FilmComp workflows track the shadow separately to keep shadowed sand out of the clean plate.
