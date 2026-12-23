# Check Shot

Find **Check Shot** under `FilmComp/Grade`. Connect a continuous sRGB shot to `images` and press **Run**. The node works with all outputs disconnected. You can also place it before or after [Finish Shot](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#finish-shot) as in [Example 12](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#12-check-a-shot-before-and-after-finishing).

- **Images alone.** Check for abrupt cuts, clipped levels, fixed texture, and signs of existing motion blur. The report gives absolute edge softness and grain readings where measurable.
- **With a reference.** Connect a film clip or still to `reference`. The report compares the shot with the film, listing the shot's measurement first. Choose similar lighting and subject matter. The clips can have different lengths and dimensions.
- **With a film profile.** Leave `reference` empty and connect **Analyze Film** or **Load Film Profile** to `profile`. A profile holds measurements only. Cut and clipping checks still run on the shot.

The `images` output passes through the original frames, including alpha. The `report` string contains the same text shown on the node. The `has_warnings` boolean is true when a warning appears, including a warning about insufficient evidence. It can drive a switch in a larger workflow.

| Finding | What to check |
| --- | --- |
| Possible cut | Inspect the listed frame and the frame before it. Numbers start at 0. A suspected cut in either clip skips the combined measurements. Split the shots and run again. Rapid camera moves can resemble cuts, and gradual dissolves can slip through. |
| Very dark frames can hide cuts | Step through the darkest part of the named clip. Check Shot adjusts sensitivity to the brightness of each pair of frames, but ignores very small changes near black to avoid mistaking noise for a cut. This note alone leaves the other measurements enabled. |
| Possible crushed blacks or clipped highlights | The report names the worst frame when at least 2% of sampled pixels fall within one 8-bit luma level of black or white, or beyond. Check the original before grading. Black bars and bright skies can trigger this warning. |
| Sharper or softer than the reference | A smaller edge softness value means sharper edges. If the render is sharper, try `optics` in **Finish Shot**. If it is softer, check focus or reduce any blur already applied. |
| More or less grain | Compare the shared brightness ranges listed in the report. Enable `grain` in **Finish Shot** to add missing grain. If there is too much, lower the strength of an earlier grain pass. |
| Possible frozen grain | Fine texture changes very little between frames. Step through a flat area at 100% in **Compare Video**. Fixed picture detail can look like frozen grain. |
| Possible existing motion blur | Moving detail looks softer along its direction of travel across multiple frame pairs. Disable `motion_blur` in **Finish Shot** and compare playback. A fast object alone does not trigger this warning. |
| Too few consistent edges or grain samples | Try a larger image or a longer excerpt from the same shot. Sharpness needs distinct edges. Grain needs flat areas away from black and white. An unavailable measurement says nothing about how closely the shots match. |

**Measurement limits.** Check Shot scans a grid on every frame for clipping and compares adjacent thumbnails for sudden changes. Sharpness, grain, and motion use up to eight sampled frames or pairs each. Motion tests need at least three frames and trackable movement. Slow, subtle, or brief blur can go undetected.

**Reading the numbers.** Each comparison uses a common long edge up to 2048 px. Edge softness must differ by more than 0.2 px and 20% of the larger value to trigger a warning. Grain must differ by more than 0.15 of an 8-bit level and 30% of the reference value. These margins allow for small differences between shots.

Video comparisons measure grain that changes between frames. A still or a per-frame profile uses spatial grain, which can include picture detail. A still cannot be compared to a moving-grain profile. For saved profiles, the node uses the largest stored grain scale that fits the shot. The grain value averages the measured RGB deviations across three grain sizes and the available shared brightness ranges.

Use the warnings to choose what to inspect. Check Shot leaves the settings and footage untouched.

## Inputs

- **images** (IMAGE). One continuous sRGB shot. Frame numbers start at 0.
- **reference** (IMAGE, optional). Optional film clip or still. Choose similar lighting and subject matter. Size and length can differ.
- **profile** (FILM_PROFILE, optional). Use a profile from Analyze Film or Load Film Profile instead of a reference. A profile contains no frames to check for cuts.

## Outputs

- **images** (IMAGE). The checked shot, unchanged.
- **report** (STRING). The node's report as text. It also shows on the node after a run.
- **has_warnings** (BOOLEAN). True when the report includes a warning.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
