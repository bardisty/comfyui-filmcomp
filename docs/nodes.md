# FilmComp node reference

[Back to the README](../README.md#nodes) &emsp; [Using your own footage](../README.md#using-your-own-footage) &emsp; [Mask guide](../README.md#which-mask-goes-where) &emsp; [Recipes](../README.md#recipes)

Search for **FilmComp** in ComfyUI to find the nodes. Expand the screenshots in each section to see the controls and reports.

| Group | Use it to |
| --- | --- |
| [Camera](#camera-filmcompcamera) | Stabilize a shot, restore its motion, or put a proxy edit back on the source. |
| [Clean plates](#clean-plates-filmcompplate) | Rebuild a background and transfer a cast shadow. |
| [Cropping](#cropping-filmcompcrop) | Fit a moving subject or fixed region to a model's canvas and paste it back. |
| [Mattes](#mattes-filmcompmatte) | Isolate one person, control refinement, or skip a pass when the subject is absent. |
| [Compositing and finishing](#compositing-and-finishing) | Blend a replacement, patch a frame, or match color, optics, motion blur, and grain. |
| [Check Shot](#check-shot) | Inspect a shot and get suggestions before or after finishing. |
| [Finish Shot](#finish-shot) | Finish a render in one node with a reference, a film profile, or a grain preset. |
| [Finish Video](#finish-video) | Finish and export a long shot in chunks. |
| [Inspect Repair](#inspect-repair) | Review a mask, clean-plate gaps, and changes outside the repair area. |
| [Film profiles](#film-profiles) | Measure one scan and reuse its look across shots or workflows. |
| [Film grain presets](#film-grain-presets) | Choose a stock and film size for a shot without a reference. |
| [Output](#output) | Work at a smaller resolution, preview masks, [compare two versions](#compare-video), and export video. |

Most nodes show a report after each run. Check it for camera drift, crop scale, clean-plate coverage, and grain by tone. A yellow `WARNING:` line means that the node did nothing, or less than you asked, such as with an empty mask, a stretched crop, or a new person missing from some frames. A mask with more frames than the shot gets a plain line, because the first frames are used and that's often right. **Track Camera**, **Match Film Look**, **Match Film Optics**, **Match Motion Blur**, **Film Grain Match**, **Film Grain**, **Check Shot**, **Finish Shot**, **Finish Video**, **Inspect Repair**, **Analyze Film**, **Load Film Profile**, and **Apply Film Profile** also expose a `report` string output.

## Camera (`FilmComp/Camera`)

- **Track Camera** tracks background features outside an exclude mask and solves each frame's transform against a single reference frame, so tracking error doesn't build up over the shot. *(Examples [01](../README.md#01-remove-traffic-from-a-film-shot), [06](../README.md#06-change-a-sign-in-a-moving-shot))*
- **Stabilize** warps frames and an optional mask onto the reference frame to lock the camera down, adding canvas margins by default so no frame edges get clipped. *(Examples [01](../README.md#01-remove-traffic-from-a-film-shot), [06](../README.md#06-change-a-sign-in-a-moving-shot))*
- **Restore Camera Move** applies the inverse track to put the original camera motion back. *(Examples [01](../README.md#01-remove-traffic-from-a-film-shot), [06](../README.md#06-change-a-sign-in-a-moving-shot))*
- **Composite to Source Resolution** puts a finished proxy replacement back on the original full-size plate. Connect the proxy after Restore Camera Move, its camera track and the stabilized cleanup coverage. Include any ground edits in that mask. The plate and proxy must share framing and timing. To recover detail, also connect the decoded crop before Paste Crop, its tracking box and the stabilized blend mask after holdouts. Use this with a crop pasted at its original tracked coordinates. A second alignment or scale adjustment will move the blend away from the crop. The node keeps the proxy's tone and restores fine detail from the crop. Pixels outside the feathered coverage stay on the source plate.

![A stabilized shot: the picture holds still while the film frame's outline moves around the padded canvas](images/stabilize.webp)

<details>
<summary>View camera nodes in ComfyUI</summary>

<img src="images/nodes_camera.webp" width="878" alt="Track Camera, Stabilize, Restore Camera Move, and Composite to Source Resolution in ComfyUI, with Track Camera's and Stabilize's reports from Example 01">

</details>

## Clean plates (`FilmComp/Plate`)

- **Temporal Clean Plate** rebuilds the real background behind a removed person from neighboring frames. Connect `gaps` to an inpainting model to fill what no other frame shows. Use `moving` for pans or tracking shots that need optical flow. On a tripod or stabilized shot, use `locked off` to enable three optional controls. **subpixel_align** corrects small background translations before averaging donor frames. **luma_match** adjusts brightness from the visible background around the repair. **edge_feather** blends outside the full removal area, including **grow**, so the performer stays covered wherever a donor is available. The **cleanup** mask shows how much came from other frames. The **valid** mask also includes untouched background. *(Example [04](../README.md#04-remove-a-person-and-their-cast-shadow))*
- **Shadow Extract** estimates the fraction of light blocked by a cast shadow in an sRGB render. Feed it a tracked shadow mask and exclude the foreground subject. The sampling radius should reach lit ground of the same material. Increase softness if rendered texture appears in the density mask. A fully occluded neighborhood has no lighting reference and contributes no shadow. *(Example [16](../README.md#16-transfer-a-cast-shadow))*
- **Shadow Composite** applies that density to an sRGB plate in linear light. At strength 1, a density of 0.6 leaves 40% of the original light. Feed a clean background directly, or connect the old shadow's removal mask together with **Temporal Clean Plate** and its **valid** output. Grow the clean plate a few pixels beyond the repair feather. Pixels with zero validity keep their source content before relighting. Check for residual shadows during long holds and extend the temporal search if needed. Raise **tint** for blue skylight in an outdoor shadow. It shifts the color and leaves the overall darkness almost unchanged. `1` matches a real shadow measured under a clear desert sky, and the default `0` is neutral. *(Example [16](../README.md#16-transfer-a-cast-shadow))*
- **Clean Static Area** removes moving objects from a static background by taking each pixel's median over the frames where nothing covers it, with optional neighbor inpainting (`fill_unseen`) for pixels that are never clear. Connect the camera track on a stabilized canvas so each frame only contributes inside its valid footprint. Leave `mask` unconnected to clean the whole frame, or connect one to clean part of it. *(Example [01](../README.md#01-remove-traffic-from-a-film-shot))*

![Clean Static Area on Example 01: SAM 3 masks the cars, then the median over unobstructed frames clears the road](images/clean_plate.webp)

<details>
<summary>View clean plate and shadow nodes in ComfyUI</summary>

<img src="images/nodes_plate.webp" width="706" alt="Temporal Clean Plate, Shadow Extract, Shadow Composite, and Clean Static Area in ComfyUI, with Clean Static Area's report from Example 01">

</details>

## Cropping (`FilmComp/Crop`)

- **Person Crop** follows a tracked person with a smoothed box and scales the crop to a canvas and frame grid for your video model. *(Example [05](../README.md#05-replace-a-person))*
- **Crop a Fixed Box** crops a fixed rectangle, with an optional region mask, and pads the frame count to the model's grid. Type the box, or set `box_from` to `mask` to fit one box around the mask in every frame, with a `margin`. That box takes the shape of your `width` and `height`, so nothing is stretched. Tiny specks of the mask are ignored and listed in the report. *(Example [06](../README.md#06-change-a-sign-in-a-moving-shot))*
- **Crop With Box** reuses a box from another crop node to cut matching crops from reference stills, auxiliary clips, or masks, padding clips the way that node did. Connect `images`, `mask`, or both. *(Example [05](../README.md#05-replace-a-person))*
- **Inpaint Crop (for video inpainting)** crops around a subject and removal mask at the model's native resolution (such as VOID at 672×384) so the fill stays sharp. It boxes one object by default. Turn off `single_object` to box every piece of the mask.
- **Paste Crop** scales a processed crop back into its box, drops padding frames, and maps an optional crop-space mask back into frame space for blending. *(Examples [05](../README.md#05-replace-a-person), [06](../README.md#06-change-a-sign-in-a-moving-shot))*

Choose the frame count rule in `frame_grid`. **Person Crop** and **Crop a Fixed Box** default to MiniMax H3 (17k+5). **Inpaint Crop** defaults to VOID (8k−3). All three also offer Wan / Hunyuan (4k+1), LTX (8k+1), or no padding.

Person Crop and Inpaint Crop size the canvas from `short_edge`. Its sides are multiples of 32, and its area is at most 1.75 times the short edge squared, so a box wider than 1.75:1, 16:9 included, can get a shorter short edge. A 16:9 box gets 1344x768 at 768 (MiniMax H3's size), 832x480 at 480 (Wan's 480p size) and 672x384 at 384 (VOID's). The 32 px sides also fit models on a 16 px grid, such as Wan, or a 32 px grid, such as LTX.

<details>
<summary>View crop nodes in ComfyUI</summary>

<img src="images/nodes_crop.webp" width="755" alt="Person Crop, Crop a Fixed Box, Crop With Box, Inpaint Crop, and Paste Crop in ComfyUI">

</details>

## Mattes (`FilmComp/Matte`)

- **Pick Tracked Person** extracts a single subject from a multi-person SAM 3 video track by selecting the object with the highest overlap against a reference mask. *(Examples [05](../README.md#05-replace-a-person), [08](../README.md#08-composite-a-replacement-render))*
- **Detail Strength Mask** generates a per-pixel strength map for face/detail refinement (such as full strength on the head with a gentler mouth weight, or only a band across the eyes and glasses), with optional `temporal_smooth` to clean up isolated SAM 3 dropouts. *(Example [05](../README.md#05-replace-a-person))*
- **Mask Present** checks whether a mask covers an area large enough to refine across at least `min_frames` frames, so a core **If/Else Switch** can skip a person or head pass cleanly when nobody is in the shot.

<details>
<summary>View matte nodes in ComfyUI</summary>

<img src="images/nodes_matte.webp" width="710" alt="Pick Tracked Person, Detail Strength Mask, and Mask Present in ComfyUI">

</details>

## Compositing and finishing

### Blend and repair

- **Replacement Composite** (`FilmComp/Composite`) matches a render's color, tone, sharpness, and black level to the plate. It fits the matte to the new subject's edges and fills gaps from neighboring frames. Choose `per frame`, `whole shot`, or `full frame`. Leave `grain` at `0` if **Film Grain Match** follows. Otherwise, `1.0` adds the measured grain. Try [08b with saved masks](../README.md#08b-composite-with-saved-masks), [08 with tracking](../README.md#08-composite-a-replacement-render), or [05 with generation](../README.md#05-replace-a-person).
- **Detail Composite** (`FilmComp/Composite`) transfers fine luminance detail while preserving the base image's color, broad shading, and silhouette. Preview `weight` through **Mask to Image**. Black preserves the base. Brighter areas show how much the refinement contributes, even when both images have identical texture. See [09](../README.md#09-advanced-character-replacement-with-minimax-h3).
- **Frame Patch** (`FilmComp/Plate`) copies a small region from an aligned donor frame to one target frame. Enter zero-based frame numbers and a convex polygon of pixel pairs in perimeter order. Feathering extends to both sides of the boundary. Check for moving objects and parallax, especially after changing framing or timing. If a frame number is past the end, or the polygon is off the frame, the shot comes back unchanged and the report says why.

<details>
<summary>Protect specific frames and control face detail</summary>

Both **Replacement Composite** and **Detail Composite** accept `holdout_frames`. Enter frames and inclusive ranges counted from zero, such as `12, 47-55, 96-105`, to preserve the original input, or leave the field empty for a continuous blend. `holdout_fade` adds transition frames outside each range. **Replacement Composite** sets the matte to zero during a holdout. For a face pass, use the body composite as the original so turns retain the actor's hat and hair.

For **Detail Composite**, align the two shots and connect the inputs as follows.

| Input | What to connect |
| --- | --- |
| `original` | The composite before refinement |
| `refined` | The refined crop pasted back into the shot |
| `mask` | The pasted crop's mask |
| `limit_mask` | The original figure matte |
| `face_mask` | For face work, the visible face in full-frame coordinates. Values above 0.5 count before the inset. |

Increase `inset` to protect a wider rim. Reduce `radius` to transfer finer textures. Edge protection rejects mismatched contours. Motion protection responds to brightness changes between adjacent base frames, including flashes and camera movement. Set it to zero for unrelated stills.

</details>

### Match tone, optics, and motion

- **Match Film Look** (`FilmComp/Grade`) maps black levels and highlights to a reference shot with a smooth roll-off. Leave `soften` at `0` if **Match Film Optics** follows. Otherwise, `-1` automatically matches the film's ratio of fine to coarse detail. See [02](../README.md#02-continue-a-film-shot-with-minimax-h3) and [03](../README.md#03-finish-a-generated-shot).
- **Match Film Optics** (`FilmComp/Grade`) matches radial chromatic aberration, edge and color softness, bloom, and halation. Run it after **Match Film Look** and before grain. See the [optics recipe](../README.md#match-film-optics).
- **Match Motion Blur** (`FilmComp/Motion`) follows optical flow to blur fast movement like a film shutter while keeping still areas sharp. See [motion blur and grain tips](../README.md#motion-blur-and-grain).

<details>
<summary>Match color or use a monochrome print tint</summary>

**Match Film Look** applies `color_strength` after the tone curve. The default `0` leaves color alone. Raise it toward `1` to match the reference's color cast across eight brightness bands, and its saturation in each of six hues, from reds to magentas. For a hue present in only one clip, the node uses the overall saturation change and blends it into the neighboring hues. The report's `Color:` line shows the correction.

On the Paris shot, the render's highlights were about 25 code values warmer than the film's on an 8-bit scale, and the colors spread 1.8 times as far. At `1`, mean chroma (CbCr) fell from 14.5 to 8.2, close to the film's 7.2. The woman's teal dress already matched closely. Adjusting each hue separately kept its chroma at 17.1 against the film's 19.8. Applying one saturation change to every hue left it at 14.8.

The cast comes from the colors that both clips show. A red wall or a blue sky can fill much more of one clip than of the other without being read as a cast. In a brightness band where one clip shows only the wall and the other only gray, the node can't tell the two apart and may still correct for it. Lower `color_strength` if that happens.

The node limits cast changes to about 15 codes per band and saturation scaling to 0.5–1.25×. It blends between shared tones and fades the correction outside the range both clips contain. Clipped whites stay neutral and luma stays fixed.

For black-and-white scans, `monochrome_print` applies a single tint sampled from the reference midtones while preserving graded luminance. It ignores `color_strength`.

</details>

### Measurement modes

**Match Film Optics** and **Film Grain Match** start in **Automatic**. Leave it on when trying different shots. The node reuses a successful measurement while the inputs and measured controls stay the same. To adjust the result by hand, switch to **Manual** first. [See both nodes in ComfyUI.](../README.md#measurement-modes)

| Node | What the node measures | What triggers a new measurement in Automatic |
| --- | --- | --- |
| **Match Film Optics** | Six corrections for color shifts, softness, bloom, and halation | Changes to `images`, `film`, or `measure_mask`. Adjusting the output `mask` or `strength` only changes the blend. A strength of zero bypasses the node. |
| **Film Grain Match** | Strength, three brightness gains, three tone levels, and three grain size gains | Changes to `film`, `render`, `region`, or the grain settings, including `measure_ring`, `feather`, and `seed`. Keep the seed fixed for comparisons. |

**Measure once** switches to **Manual** after a successful measurement. **Measured** means the controls still match that result. **Adjusted** means a measured control has changed. In Manual, Optics can run with `film` disconnected. Grain Match still needs `film` to measure texture and generate grain on each frame.

**Inputs changed** appears in Manual after a run if the inputs differ from the last measurement. The report names the changed inputs. Keep the values to carry a look across shots, or reconnect the reference, click **Remeasure**, and press **Run**. After a successful measurement, the node returns to the mode you were using.

**Remeasure** requests one fresh measurement. If the node skips measurement or the attempt fails, the controls stay unchanged. Check the report and click **Remeasure** again to retry with the same inputs.

**Saved workflows.** Each node saves the measured values, relevant settings, and hashes of the footage and masks in `measurement_state`. No frames are stored there. If an older workflow had `auto_detect` on, it opens in **Measure once**. If it was off, it opens in **Manual**. Input warnings become available after the first successful measurement.

**API prompts.** The `auto_detect` input accepts the three mode names or the original booleans. A connected Boolean controls measurement on each run, so the button is disabled while connected. Set the Boolean to true to measure or false to use the current controls.

### Check Shot

Find **Check Shot** under `FilmComp/Grade`. Connect a continuous sRGB shot to `images` and press **Run**. The node works with all outputs disconnected. You can also place it before or after [Finish Shot](#finish-shot) as in [Example 12](../README.md#12-check-a-shot-before-and-after-finishing).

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

### Finish Shot

Find **Finish Shot** under `FilmComp/Grade`. Connect one continuous sRGB shot to `images`. The output keeps its frame count, dimensions, and alpha. Try [Example 11](../README.md#11-finish-a-shot-in-one-node) to compare the result with the original.

Choose one source for the look. Connecting both `reference` and `profile` raises an error.

- **Reference.** Connect a film clip or still to `reference`. Pick similar lighting and subject matter. The clips can differ in length and size. Only the enabled passes take measurements.
- **Profile.** Connect **Analyze Film** or **Load Film Profile** to `profile`. Finish Shot uses those measurements and fits the corrections to the new render.
- **Images alone.** Leave both inputs empty. Only motion blur and grain run. Choose a [stock](#film-grain-presets) to add grain at the preset's usual gauge. This adds grain even if the render already has texture.

The switches run in the order below. Turn off any pass the render already has.

| Switch | What it does |
| --- | --- |
| `tone` | Matches black and white points while protecting the midtones. |
| `color` | Matches color cast and saturation at half strength. Turn this off to keep the render's palette. |
| `optics` | Adds missing softness and lens effects where both shots provide reliable measurements. It cannot sharpen a soft render. |
| `motion_blur` | Follows movement in the render with a 180-degree shutter, nine samples, and a 2 px per frame motion threshold. Skips shots shorter than three frames. Turn it off for batches of unrelated stills. |
| `grain` | With a reference or profile, adds only the missing grain after motion blur. A reference clip uses moving grain and a still uses spatial grain. With either input connected, the stock preset is ignored, even if the report says grain was skipped. |

**Strength and mask.** At `strength` 1 the full finish applies. At 0 the node passes the input through. Connect a single `mask` or one per frame. White applies the finish and black keeps the original. Measurements use the whole shot. The node blends the finished RGB once, so a gray edge at 50% and strength 0.6 applies 30% of the finish. Keep the advanced `seed` fixed when comparing changes.

Read `report` for measured changes and skipped effects. For control over individual matching strengths, use [Apply Film Profile](#film-profiles). For a different shutter or film gauge, use [separate passes](../README.md#finish-a-generated-shot).

### Film profiles

Find all four nodes under `FilmComp/Grade`. Try [Example 10](../README.md#10-reuse-a-film-profile) with the two bundled convertible clips.

| Node | How to use it |
| --- | --- |
| **Analyze Film** | Connect a continuous shot to `film`. The `profile` output carries the reference measurements. Connect it to several **Apply Film Profile** or **Finish Shot** nodes to finish multiple shots in one workflow. |
| **Apply Film Profile** | Connect the new frames to `images` and a `FILM_PROFILE` to `profile`. The output keeps the input dimensions, frame count and alpha. The report describes the corrections for this shot. |
| **Save Film Profile** | Connect the profile, enter a name without a path or extension, and run. The node writes `output/filmcomp_profiles/<name>.json`. If the name is taken by different measurements, it adds a number. The `path` output gives the actual filename relative to the output directory. |
| **Load Film Profile** | Choose a saved file. **Save Film Profile** adds new files to the list. To use a profile on another machine, copy the JSON into that machine's `output/filmcomp_profiles/` folder and refresh ComfyUI. Connect the loaded profile directly to **Apply Film Profile**, **Finish Shot**, or **Finish Video**. |

If the file menu says **Check output/filmcomp_profiles**, make sure ComfyUI can read that folder. Use a regular directory for `filmcomp_profiles`. Symbolic links and Windows junctions are unsupported.

Profiles saved by FilmComp 0.10 or earlier still load, and their results barely change. They can still read a large colored surface as a color cast. Run **Analyze Film** on the reference again and save a new profile to fix that. Older versions of FilmComp can't read the new files.

**Choosing a reference.** Use display-referred sRGB footage with similar lighting and subject matter. The clips can have different lengths, frame rates, and resolutions. A cut or a large exposure change can skew the measurements. The profile stores numbers only, so the source footage can stay offline after saving.

**Adjusting the result.** Each pass measures the shot it receives. Set a pass to zero to skip it. Use `strength` to blend the combined result with the original. An optional `mask` limits this final blend. White applies the profile, black keeps the input, and gray blends the two. Use one mask for the shot or one per frame. The whole shot contributes to measurements even when a mask is connected.

| Control | What it changes |
| --- | --- |
| `tone_strength` | Maps the black point and highlights toward the scan while protecting the render's midtones. Flat references skip this pass. |
| `color_strength` | Matches cast by brightness and saturation by hue. Start at the default of 0.5. Reduce it if different scenery shifts the palette too far. |
| `optics_strength` | Adds missing optical softness, red and blue shifts, color softness, bloom and halation. Effects without reliable edges in both shots are skipped. |
| `grain_strength` and `seed` | Add the missing grain by size, brightness and RGB channel. Keep the seed fixed when comparing adjustments. If a separate grain pass follows, set this strength to zero. |

**Grain measurement.** In **Analyze Film**, `auto` measures the differences between neighboring frames in still areas. If a transfer repeats frames to change the frame rate, the sampler looks for a nearby pair of distinct frames. A single image uses spatial measurements. Choose `per frame` to include frozen texture, or `off` to omit grain. On small images, spatial measurements can mistake picture detail for grain.

Check the report for missing samples. The node interpolates between measured tones and uses the nearest measured amount at the ends. If no tones are reliable, Apply skips grain. Profiles store measurements at several sizes to account for fine grain lost during resizing. If an older profile came from footage with repeated frames or gives too much grain on a smaller render, run **Analyze Film** on the original reference and save the profile again.

Optics and grain analysis use a long edge of up to 2048 pixels. Larger outputs keep their dimensions, with grain scaled to the picture. Grain finer than the analysis resolution can be lost. Profiles fit a shot as a whole. For a grain match around an individual repair, use **Film Grain Match** with `region`. Motion blur depends on movement in the new shot. **Finish Shot** measures that motion before adding grain. For a custom shutter, use **Match Motion Blur** separately before the grain pass.

### Choose a grain node

| If you have… | Use | How it works |
| --- | --- | --- |
| A film reference | **Film Grain Match** | Measures three grain sizes and RGB correlation, then adds moving grain to a region or the whole shot. Choose [Measure once](#measurement-modes) to tune the gains by tone and grain size. See [03](../README.md#03-finish-a-generated-shot). |
| A render alone | **Film Grain** | Choose a `stock` and `gauge`. The GPU generates fresh grain for each frame, strongest in the midtones, without raising blacks or dulling whites. See [07](../README.md#07-add-film-grain-to-a-generated-shot). |

Both nodes live under `FilmComp/Grain` and report grain in the same units. On the H3 render, the `16 mm color, 1950s (measured)` preset produced 97–124% of the original film's moving grain across darks, midtones, and highlights without a connected reference.

**Film Grain Match** matches moving grain by default. Set `match` to `grain per frame` to count frozen texture too. That mode measures each frame on its own, so it needs about 160 pixels on the short side, and more when the film is resized down to the render's size (about 250 for 4 times). Below that the report warns that the picture's shading can look like grain.

<details>
<summary>View compositing and finishing nodes in ComfyUI</summary>

<img src="images/nodes_finish.webp" width="848" alt="Replacement Composite, Frame Patch, Detail Composite, Match Film Look, Match Film Optics, Match Motion Blur, Film Grain Match, and Film Grain in ComfyUI, with the reports from Examples 03 and 07">

</details>

### Film grain presets

[Compare the presets on frame 50 of the red convertible](../README.md#choose-a-grain-preset) or open [Example 15](../README.md#15-compare-grain-presets) to play any two together.

**Film Grain**, **Finish Shot** and **Finish Video** share the same `stock` menu. The two finishing nodes use the preset's gauge when grain is enabled and both `reference` and `profile` are empty. With either connected, they use the measured grain instead. The default 1950s preset comes from the bundled film scans. The other eleven are creative interpretations.

| Stock | Default gauge | What to look for |
| --- | --- | --- |
| `16 mm color, 1950s (measured)` | 16 mm | The texture of the example scans, strongest in the midtones. |
| `color negative, fine grain` | 35 mm | Light, fine color texture on smooth surfaces. |
| `color negative, fast` | 35 mm | More visible grain than the fine negative, even in shadows. |
| `color reversal` | 16 mm | Color texture concentrated in darker midtones. |
| `black-and-white, fine grain` | 35 mm | Fine neutral grain, strongest just above middle gray. |
| `black-and-white, fast` | 35 mm | Stronger neutral grain over a wide range of tones. |
| `65 mm color, fine grain` | 65 mm | Very subtle grain. Check a flat area at full resolution. |
| `35 mm color, pushed` | 35 mm | More variation between color channels, especially in shadows. |
| `Super 16 color, documentary` | Super 16 | Finer texture than the 1950s preset across a broad range of tones. |
| `16 mm black-and-white, newsreel` | 16 mm | Bold neutral grain on lighter midtones such as pale walls or pavement. |
| `Super 8 color, home movie` | Super 8 | Coarse color grain that tapers off in highlights. |
| `8 mm black-and-white, reversal` | 8 mm | Large, soft grains with the most texture in darker midtones. |

On **Film Grain**, leave `gauge` at `from stock` to use the table above. A specific gauge overrides the film size even when the stock name includes one. The report shows the active gauge and any override. Smaller gauges make grain larger and stronger at the same output resolution.

Adjust `strength` for the amount and `size` for the scale of the texture. Use `shadows` and `highlights` to change the amount near either end of the tonal range. Set `color` to `0` for neutral grain on any preset. Black-and-white presets always add neutral grain and keep the picture's original color. Keep the seed fixed while comparing settings.

## Output

Find these nodes under `FilmComp/Write`.

- [**Working Resolution**](#working-resolution) loads a whole clip or a frame range at the chosen short edge. It outputs frames, matching audio, frame rate, and a source reference.
- [**Finish Video**](#finish-video) reads a file directly and writes the finished shot in chunks.
- **Preview Video** plays a temporary H.264 copy inside the node. Connect a mask to see it overlaid in yellow.
- [**Compare Video**](#compare-video) plays two versions in sync. Drag a wipe across the frame or see which pixels changed.
- [**Inspect Repair**](#inspect-repair) checks mask edges and jumps to frames that need a closer look.
- **Write Video** uses the PyAV and FFmpeg libraries included with ComfyUI. It preserves rates such as `24000/1001`, applies BT.709 conversion and tags, and can save a review copy in the same pass as the master. The videos and the JSON sidecar carry the workflow with its prompts and seeds, so dropping any of them on the canvas opens it again. `embed_workflow` keeps it out of the videos, here and in **Finish Video**. The sidecar still has it, unless ComfyUI runs with `--disable-metadata`. If you cancel an export, its unfinished files are deleted.

| Delivery | Format | Bit depth | Container |
| --- | --- | --- | --- |
| Editing master | ProRes 422 HQ | 10-bit | MOV |
| Browser review | H.264 | 8-bit | MP4 |
| Lossless archive | FFV1 | 10-bit | MKV |
| Element with matte | ProRes 4444 | 10-bit with alpha | MOV |

**File names.** Set `filename_prefix` to a path under ComfyUI's output folder. For a dated folder, use `%date:yyyy-MM-dd%/shot` or `%year%-%month%-%day%/shot`. In a prompt sent through the API, only the second works. Avoid the time of day, because a name that changes on every run exports the shot again each time. On Windows, the run stops before it starts if the name contains a character Windows doesn't allow, such as a colon.

For **ProRes 4444**, connect the matte from **Restore Camera Move** or another mask source. The writer records straight, full-range alpha in the file and describes it in the sidecar. The color at the element's soft edge is the finished composite, so it carries the plate behind the element. At source resolution, alpha is zero beyond the feathered coverage, where the image comes from the original plate, so keep the matte inside the coverage. Write Video warns when it extends beyond that area. See [Video I/O](../README.md#video-io) for conversion details.

<details>
<summary>View output nodes in ComfyUI</summary>

<img src="images/nodes_output.webp" width="782" alt="Working Resolution, Write Video, and Preview Video in ComfyUI">

</details>

### Finish Video

Connect an untrimmed file from **Load Video** to `video`. Use one continuous shot per run. The node finishes and writes the file directly, then returns its relative `path` and a text `report`. [Example 13](../README.md#13-finish-a-video-in-chunks) includes both clips. For phone footage and screen recordings, check [variable frame rate](#variable-frame-rate).

| Control | How to use it |
| --- | --- |
| `chunk_size` | Frames to process together. Start with 0 to choose from available system RAM. To reduce memory further, try 4, 2, or 1. |
| `start_frame`, `frame_count` | Select the total range to export. Frames count from zero. A count of 0 runs to the end. Leave both at 0 for the whole video. |
| `working_resolution` | Cap the short edge for processing and export. Smaller inputs keep their size. Choose **source** to keep the original dimensions on larger files. The exported width and height must both be even. |
| `reference`, `profile` | Connect a second **Load Video** or a film profile. The node samples the entire reference independently of the render range. A reference can have an odd width or height. With both inputs disconnected, the node can apply motion blur and stock grain. |
| `include_audio` | Keep the render's audio for the selected range. An untrimmed export keeps the original audio tail. |
| `format`, `review_copy` | Choose ProRes 422 HQ, H.264, or FFV1. Enable the review copy to write an H.264 preview alongside ProRes or FFV1. |

**What happens during Run.** The node counts frames, samples the shot to fit the enabled passes, then writes both files in one pass. It reports completed chunks and remaining frames. Counting and sampling take extra time. Keep the files available until the export finishes.

**Recovering a finished export.** If Windows briefly locks a file, **Finish Video** retries the move automatically. If a file still cannot move, the error gives the path to a `.filmcomp-...` folder and lists any files left in the output folder. Close any app holding the files open, then move the master, review copy, and JSON file together to a free location. You can use the finished files without running the workflow again.

The [Finish Shot controls](#finish-shot) work the same way here. Motion blur uses the adjacent frames across each join. Grain follows one seeded sequence for the selected range. Changing `chunk_size` keeps the same sample positions. Changing the range can change the measured look.

**Memory.** Automatic sizing allows up to a quarter of currently available system RAM, capped at 1 GiB, for the image windows. It chooses between 1 and 64 frames. Measurement samples, codecs, optical flow, and GPU work need additional memory. If a single frame still needs too much memory, lower `working_resolution`.

For masks, compositing, or further processing in the graph, use **Working Resolution** and **Finish Shot**. Only the operations inside **Finish Video** run in chunks.

### Working Resolution

Connect an untrimmed file directly from **Load Video**. Choose the range here so the images, audio, and source reference all start at the same point. [Try frames 50 through 61 in Example 11.](../README.md#load-a-frame-range)

| Control | What it selects |
| --- | --- |
| `working_resolution` | Short edge of the loaded frames, and of a whole-shot export. Choose **source** to keep the clip's own size, for example to finish a 4K render. Check the RAM estimate first. |
| `start_frame` | First frame to include, counting from zero. The output batch always starts at frame 0. |
| `frame_count` | Number of frames to load. Set it to 0 to continue through the end. Leave both controls at 0 to load the whole file. |

If fewer frames remain than requested, the node loads the available frames and reports the shorter range. A start beyond the last frame stops the run.

**Before Run.** With **Load Video** connected directly, **Estimated image RAM** updates when you change the file, range, or size settings. The node reads the video header, and warns when a clip has an odd width or height, because the run would stop there. **About** means the frame count comes from duration and frame rate. If the length is unknown, set a positive `frame_count` to see an upper limit labeled **Up to**. The estimate is unavailable if you connect another node to the filename, size, or range controls.

The estimate covers this node's working images at 12 bytes per pixel per frame (three 32-bit color channels). **Available** shows system RAM available on the machine running ComfyUI. Click **↻** to refresh it. Leave space for audio, reference clips, cached results, and later nodes. The estimate excludes GPU workloads.

**RAM warning.** The decoder temporarily holds a 16-bit copy of the frames, adding up to 50% to the batch size. If the combined size reaches available RAM, the node suggests a lower resolution or a shorter batch. Each suggestion aims to keep the output images within half the available RAM. The node leaves your settings unchanged.

![A 1,200-frame batch at 1080p needs 27.81 GiB with 12.49 GiB available. Working Resolution suggests 480p or a frame count of 269.](images/working_memory_warning.png)

**After Run.** The report replaces the estimate with the actual source range, image batch size, and export size. When the clip was scaled, it gives two sizes. Finishing the whole shot exports the working size, so raise `working_resolution` for a larger file. A repair with `source` and `coverage` connected to **Write Video** exports at the size of the original film. **Write Video** reports the size, frame count, frame rate, and length of the file it wrote.

**Alignment.** For a replacement, select the same moment and duration in the film and render. Apply the same cut to any animated masks loaded separately. For example, in [08b](../README.md#08b-composite-with-saved-masks), use **Image From Batch** on the loaded mask images before separating the color channels. A single mask can still cover the whole selection. Downstream frame numbers, including **Compare Video**'s `start_frame`, count from the start of the selection.

**Sound.** Connect `audio` and `fps` from the selected clip to **Write Video**. A range includes only the corresponding audio samples. Write Video keeps all supplied samples, and warns when they outlast the picture because a later step shortened the batch. It also says when the film has sound and none was connected.

**Write Video** and **Finish Video** keep multichannel audio. They use the source speaker layout when available and supported by the codec. For audio without speaker labels, FilmComp uses FFmpeg's default layout for the channel count, such as 5.1 for six channels.

**Source-size export.** Enable `deliver_at_source_resolution` and connect `source` and `coverage` to **Write Video**. Both the master and review copy start at the selected source frame. The writer rereads larger originals one frame at a time and keeps the film outside the coverage mask. The report warns when that cuts off part of your edit and lists the frames. If `coverage` isn't connected, the run stops before the nodes that make the images. For a stabilized mask, connect the camera `track` too. Include the ground mask and its switch if you replaced the ground. See [Example 04](../README.md#04-remove-a-person-and-their-cast-shadow) for the wiring without a track, and [Example 06](../README.md#06-change-a-sign-in-a-moving-shot) with one.

#### Variable frame rate

**Working Resolution** and **Finish Video** count from the beginning of the file in playback order. A late start can take longer to load. Skipped frames stay out of the image batch. Later passes use the recorded timestamps to find the same frames again.

If the rate varies, the report shows the average fps for the selection. FilmComp keeps every selected frame once and cuts audio from the first selected timestamp up to the next frame after the selection. The output spaces the frames evenly, so motion can shift relative to sound within the shot. For precise lip sync, convert to a constant frame rate before choosing the range. If timestamps are missing or out of order, the report warns that audio cuts use the file's stated rate.

### Inspect Repair

Connect the edit `mask` and press **Run**. **Mask only** shows the soft matte in grayscale. The readout tracks its share of the frame as you scrub. Add the inputs below for more checks, or try [Example 14](../README.md#14-inspect-a-repair) with a deliberately tight export mask.

| What to connect | What to look for |
| --- | --- |
| `original` or `repaired` | **Overlay** tints the selected area yellow on the image. With both connected, the repair is the backdrop. Hold **A** to see the original. |
| Both images | **Vertical wipe**, **Side by side** and **Difference** compare before and after. Pink in **Overlay** marks changed pixels outside the mask. |
| `coverage` | Connect the area you plan to send to **Write Video**. Its turquoise outline becomes the boundary for the pink warnings. The node checks the mask against coverage even without images. With both images it also checks changed pixels. Each outside pixel counts once. |
| `valid` from **Temporal Clean Plate** | Red marks missing or partly recovered background anywhere in the frame where `valid` is below `0.99`. Stripes mark pixels that also fall outside the boundary and trigger a pink warning. |

Use **Edges** to see the outlines without the fill or warnings. The yellow line follows the mask at 50% opacity. **Mask only** and **Coverage only** show the feathering. The area percentages and outside checks count pixels above 1% opacity so they include soft edges beyond the yellow line.

**Next flag** and the previous flag button wrap through the selected range. They stop on gaps, outside pixels, empty masks and abrupt changes in mask area. An **Area jump** means the mask more than doubled or fell below half its previous size between two adjacent nonempty frames. An empty mask can be correct when a subject leaves the shot.

Choose **Flags only** to isolate red and pink pixels on black. **Focus** zooms to those pixels, or to the mask if there are none. Double-click to fit the frame again. The [Compare Video playback and zoom shortcuts](#compare-video) work here too. The `report` lists affected frame ranges. The node leaves the repair untouched and stores previews in ComfyUI's temporary directory.

**Check alignment first.** Use the same resolution, frame timing and camera coordinates for every input. For a stabilized mask, compare the stabilized images before restoring the camera move. One still holds for the shot. Animated inputs must cover the selected range. A longer mask track can extend past the render.

**If the whole frame turns pink**, check the two images before applying grain or a full-frame grade. By default a change greater than 2 levels in any RGB channel counts, on a 0–255 scale. Alpha is ignored. Adjust `change_threshold` to ignore small differences. If the repair includes a shadow or background cleanup, include that area in `coverage` too.

Set `fps` for playback. Advanced `start_frame` counts from zero in the input batch, and the check starts at frame 0 if it is past the end. A `frame_count` of `0` checks the rest. Set `max_width` to limit preview size or leave it at `0` for full detail. Counts use the input pixels before resizing or converting to an 8-bit preview. Set `enabled` to false to skip the inspection and its input branches.

### Compare Video

Connect the **before** and **after** `IMAGE` batches to **A** and **B**. Set `fps` to the shot's frame rate and press **Run**. For a grain check in [Example 03](../README.md#03-finish-a-generated-shot), connect **Match Motion Blur** to **A** and **Film Grain Match** to **B**. This isolates the grain pass.

<img src="images/compare_video.png" width="600" alt="Compare Video showing frame 15 from Example 08’s film on the left and replacement render on the right, separated by a vertical yellow line.">

| To check | Try this |
| --- | --- |
| Motion and timing | Play or scrub both clips together. Click the picture, then use **Space** to pause or play and **←** / **→** to step. With **Shift** the arrows move 10 frames. **Home** and **End** jump to the first and last frame. The counter shows the current and last frame numbers in the selected range. In [Example 10](../README.md#10-reuse-a-film-profile), `50 / 61` means the first of 12 pairs, starting at frame 50 of the input batches. |
| An edge or color change | Drag the yellow line in **Vertical wipe** or **Horizontal wipe**. Switch to **Side by side**, **A only** or **B only**. Hold **A** on the keyboard or press **Hold A** to see the original until you release it. |
| Grain and sharpness | Choose **100%** for one preview pixel per screen pixel. Click the picture, then turn the wheel to zoom at the pointer. Or use **Zoom to region** beside the zoom menu and drag a box. **Shift-drag** pans both views. Double-click or press **0** to fit the whole frame. |
| Small changes | Choose **Difference**. Matching RGB values appear black. Raise the gain from **1×** up to **32×** to brighten the absolute difference in each channel. |
| Where an edit stops | Connect a `mask` before running. Toggle **Mask** to tint the selected area yellow. A single mask holds for the shot. A moving mask needs a frame for each source frame through the end of the comparison. |

<details>
<summary>Read the difference view in Example 03</summary>

Here **A** is the original render and **B** is the finished ProRes master. At **4×** gain the bright outlines show where the passes changed the grille and windshield edges. Look at the fine speckles on the hood to see the added grain. Step forward to check that it moves.

<img src="images/compare_difference.png" width="630" alt="Frame 50 at 100% zoom and 4× difference gain, with bright edges on the grille and fine grain on the hood.">

</details>

**Frame alignment.** The inputs can differ in size, such as a 480p render against its 1080p upscale. The viewer shows the larger one at its own size and upscales the other to match. The aspect ratios must agree to within 5%, so crop a clip if its framing differs. The viewer pairs frames by index, so trim and align the clips first. A single image stays fixed against a moving clip. Two videos play to the end of the shorter one. If `start_frame` is past the end, the preview starts at frame 0 and says so under the picture. Playback is silent.

**The saved view.** The mode, gain, and zoom are saved with the workflow, and changing them doesn't run the node again. If you undo an edit or switch to another workflow tab and back, the last preview is still there.

**Temporary previews.** Compare Video and Inspect Repair each keep the last successful preview for an open viewer. A new preview replaces the old files only after every frame has been written. FilmComp keeps up to 64 viewer entries per ComfyUI session and retires the least recently used first. If a preview expires or the temp folder is cleared, press **Run** to rebuild it.

**Disk space and playback speed.** Each pair shares one temporary PNG in ComfyUI's temp folder. The viewer rounds clipped RGB values to 8 bits, ignores alpha and keeps the larger input's dimensions by default. Full-resolution pairs can take substantial disk space and play slowly over a network. In the advanced controls, set `start_frame` and `frame_count` to inspect a short passage, or reduce `max_width` for playback. A count of `0` includes every remaining pair and a width of `0` preserves the original size. Connect a false Boolean to `enabled` to skip the comparison.
