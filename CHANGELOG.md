# Changelog

What changed in each FilmComp release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-filmcomp/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.6.0 are only on that page.

## 0.12.1: Examples 05, 06 and 09 no longer need KJNodes

Examples 05, 06 and 09 no longer need KJNodes, so none of FilmComp's examples do. They now use ComfyUI's own hidden links in place of Set and Get nodes, which leaves them with about half the nodes or fewer. Reopen them from the template browser to get the new versions. They give the same results as before, and your saved workflows still load. The FilmComp nodes haven't changed.

### Before you update

- **Nothing to do** for saved workflows. They load and run as before.
- **Examples 05, 06 and 09** have new versions in the template browser. Copies you saved earlier still use Set and Get, so keep KJNodes installed if you want to open them.

### New

- **Examples 05, 06 and 09** are much smaller: 05 went from 178 nodes to 89, 06 from 133 to 57, and 09 from 343 to 125. A name such as `FILM_FRAMES` beside an input or output is a hidden link, usually to another group. Hover over the name to see its wire. ComfyUI 0.48 and later show one name for all the links of an output. Older versions repeat it for each link, and the workflow runs the same.

### Fixed

- **Example 09** has room for its reports and previews, so nodes no longer cover each other after a run.

## 0.12.0: Cancel works on slow nodes, and exports reopen their workflow

Slow nodes now show progress and stop when you press Cancel. Nodes also warn you when they did nothing, or less than you asked. Drop an exported video on the canvas to open the workflow that made it. Those files include your prompts, so turn off embed_workflow before you export for someone else. Example 09 now needs MiniMax H3 Pro 0.12.0 or later. Your saved workflows still load, and their pictures don't change.

### Before you update

- **Write Video** and **Finish Video** now store the workflow, prompts included, in every video they write, ProRes and FFV1 masters too. Turn off `embed_workflow` before you export a file for someone else. The JSON file next to the video still has the workflow.
- **Example 09** needs MiniMax H3 Pro 0.12.0 or later. Its prompts are now included, so it runs without an API key.
- **Reopen the examples** from the template browser to get their new versions. In Examples 01, 03, 05, 06, 07, 08, 08b, 11 and 16, the sound of your own clip now reaches the exported file. If you work from a saved copy, connect `audio` to **Write Video** yourself.

### New

- **Cancel and progress** work on every slow node. A run usually stops within a second, and a cancelled export deletes its unfinished files. Replacement Composite used to run for more than a minute after Cancel in our slowest test.
- **Warnings** show up in yellow on the node. **Write Video** warns when `coverage` cuts off part of your edit and when the sound outlasts the picture. **Replacement Composite** lists the frames where the new person is missing. The crop nodes say when they had to stretch the picture. Other nodes warn about empty masks, dropped frames and controls that had no effect.
- **Write Video** and **Finish Video** files open their workflow when you drop them on the canvas, and so does the JSON file next to them.
- **Crop a Fixed Box** can fit its box to a mask. Set `box_from` to `mask` and choose a `margin`. The box takes the shape of your `width` and `height`, so nothing is stretched. [Example 06](https://github.com/bardisty/comfyui-filmcomp/blob/v0.12.0/README.md#06-change-a-sign-in-a-moving-shot) uses it.
- **Compare Video** and **Inspect Repair** zoom at the pointer. Click the picture, then turn the wheel. Shift and an arrow key moves ten frames, and Home and End jump to the first and last. The mode, zoom and gain are saved with the workflow, so Ctrl+Z can undo a change of view.
- **Node Info** in ComfyUI shows the guide for each FilmComp node.
- **Working Resolution** has a `source` choice that keeps the clip's own size, for finishing a 1440p or 4K render.
- **Masks need fewer extra nodes.** **Crop With Box** accepts a `mask`, **Temporal Clean Plate** has a `gaps` output for an inpainting model, and **Clean Static Area** cleans the whole frame when you leave `mask` unconnected.
- **`holdout_frames`** takes single frames as well as ranges, for example `12-19, 47`. You can paste them from Inspect Repair's report.

### Fixed

- **Working Resolution** reports the size that an export will really have. It used to say that a whole shot would come out at full size after scaling it down to 720p.
- **Dated file names** such as `%date:yyyy-MM-dd%/shot` work in **Write Video** and **Finish Video**. On Windows, some of them used to leave only what looked like an empty file, with the video hidden inside it.
- **Write Video** makes the master and the review copy in one pass. Exporting a repair at the film's size took about 30% less time in our test. If such a repair has no `coverage` connected, the run now stops before the slow nodes.
- **Compare Video** and **Inspect Repair** start at frame 0 when `start_frame` is past the end of a short clip. They used to stop the run. They also keep their picture when you undo an edit or switch workflow tabs.
- **Inspect Repair** no longer hides its playback controls under the report in Nodes 2.0.
- **Load Film Profile** lists a new profile as soon as **Save Film Profile** writes it.
- **Examples 02, 03, 05 and 06** leave room for reports and previews, so nodes no longer cover each other after a run.
- **Example 09** has a new thumbnail in the same style as the other examples. It shows the original film beside the finished composite.

## 0.11.0: More accurate color matching and a shadow transfer example

Color matching no longer mistakes a large red wall or a blue sky for a color cast. Results change in Match Film Look, Apply Film Profile, Finish Shot and Finish Video. To update a saved film profile, analyze its reference again. Example 16 puts a generated figure on real footage with its shadow and footprints, and needs no model downloads. Clips with 7.1 audio no longer crash ComfyUI on older versions of PyAV.

### Before you update

- **Match Film Look**, **Apply Film Profile**, **Finish Shot** and **Finish Video** match color differently, most of all when the two clips show different things. Finish Shot and Finish Video match color by default. There is no setting for the old match, so finish any shot that has to stay the same before you update.
- **Saved film profiles** still load, and their results barely change. To get the new color match, run **Analyze Film** on the reference again and save a new profile. FilmComp 0.10 can't open the new files.
- **Replacement Composite** adds about 30% more grain at the same `grain` value. Multiply the value by 0.77 to keep the old look. The setting is off by default.
- **Temporal Clean Plate** now fills box-shaped masks when `camera` is `moving`, and so does **Replacement Composite** when `revealed_background` is `footage`. They used to leave part or most of the area as it was. Masks shaped like a person look the same as before.
- You don't need to reopen any example.

### New

- **Example 16** puts a generated astronaut on the White Sands plate from Example 04. It keeps the astronaut, the shadow, the footprints and the dust from the render, and everything else stays real footage. It needs no extra node packs or API keys. [Try Example 16](https://github.com/bardisty/comfyui-filmcomp/blob/v0.11.0/README.md#16-transfer-a-cast-shadow).
- **Shadow Composite** has a `tint` input that adds the blue of the sky to an outdoor shadow. At `1` it matches a real shadow under a clear desert sky. The default of `0` keeps shadows neutral.
- **Compare Video** accepts clips of different sizes, such as a render and its upscale. It enlarges the smaller one to match. The two aspect ratios have to be within 5% of each other.

### Fixed

- **Match Film Look** now finds the color cast from the colors that both clips show, and so do the other three nodes that match color. When the same red wall filled 60% of the film and 20% of the render, the grays used to shift by about 15 of 255 levels at full strength. They now stay where they are. The saturation in the report now describes the colored areas of the picture.
- **Working Resolution** and **Finish Video** read clips with 7.1 audio on every version of PyAV that ComfyUI allows. PyAV 17 and 18 used to crash, and those are the newest versions for Python 3.10 and 3.11.
- **Replacement Composite** matches the grain of the footage when `grain` is `1`. It used to add about three quarters of what was missing.
- **Temporal Clean Plate** recovers about 97% of a 200-pixel box in our tests with a moving camera, up from 19%.

## 0.10.0: Finish a shot in one node and export long takes in chunks

Match a render to film in one node with Finish Shot, or use Finish Video to export a long take in chunks. Try Example 11 to compare the results frame by frame without downloading any models. Reopen Examples 01, 02, 03, 05 and 08 for automatic measurements when you change footage.

### Before you update

- **Match Film Optics** and **Film Grain Match** now start in **Automatic**. Older workflows open in **Measure once** if `auto_detect` was on, or **Manual** if it was off. Switch to **Manual** before fine-tuning a measurement. Click **Remeasure** and press **Run** for a fresh reading.
- **Examples 01, 02, 03, 05 and 08** use **Automatic** when reopened from the template browser. If you load workflows from disk or link to them in scripts, the folder has moved from `examples/` to `example_workflows/`.

### New

- **Finish Shot** matches tone, color, optics and grain to a reference clip, still or saved profile. Switch individual passes on or off, apply motion blur before grain, or limit the finish to a mask. [Try Example 11](https://github.com/bardisty/comfyui-filmcomp/blob/v0.10.0/README.md#11-finish-a-shot-in-one-node).
- **Finish Video** reads directly from **Load Video** and writes a master and optional H.264 review copy without holding the whole shot in RAM. It measures the look once and keeps motion blur and grain continuous across chunks. Example 13 uses eight frames per chunk. Set `chunk_size` to `0` for automatic sizing.
- **Working Resolution** estimates image RAM before you run. Use `start_frame` and `frame_count` to load a section with matching audio. On variable-rate footage, this node and **Finish Video** keep each selected frame once at the average rate. Timing within the shot can shift.
- **Analyze Film** measures a reference once. In Example 10, **Save Film Profile** stores those measurements in a JSON file without any footage. Connect **Load Film Profile** to **Apply Film Profile** to match another shot.
- **Check Shot** flags possible cuts, clipped highlights, crushed blacks and frozen grain. Connect a reference or profile to compare sharpness and grain before and after finishing in Example 12.
- **Compare Video** plays two versions in sync. Drag the wipe, step through frames or amplify the difference. [Example 08b](https://github.com/bardisty/comfyui-filmcomp/blob/v0.10.0/README.md#08b-composite-with-saved-masks) uses a bundled render and moving masks to composite a replacement without downloading models.
- **Inspect Repair** highlights empty masks, gaps in a clean plate and changes outside the area you plan to export. Use **Next flag** in Example 14 to jump to a problem frame.
- **Film Grain** adds six presets, from fine 65 mm color to coarse 8 mm black-and-white reversal. Compare any two side by side in Example 15. The same presets are available in **Finish Shot** and **Finish Video**.
- **Example 04b** uses ComfyUI's built-in VOID nodes to fill gaps left by **Temporal Clean Plate**. [Compare it with ProPainter](https://github.com/bardisty/comfyui-filmcomp/blob/v0.10.0/README.md#white-sands-benchmark) on the same White Sands footage.

### Fixed

- **Write Video** preserves multichannel audio, including 5.1 from **Working Resolution**. On the classic canvas, opening the video preview no longer causes a duplicate export on the next unchanged run.
- **Match Motion Blur** accepts `bfloat16` images and skips blur when frames are too narrow for optical flow.
- **Example 05** leaves room for the loaded portrait so the photo preview no longer covers the H3 text encoder.

## 0.9.2: Remove people and cast shadows with ProPainter

Example 04 now removes a walker and their shadow with Temporal Clean Plate and ProPainter. Install ComfyUI ProPainter Nodes to try it. Example 05 writes the swap and face prompts from a short description. It sends images to Claude by default, or you can use Qwen3-VL 8B locally. Reopen both examples from the template browser after updating.

### Before you update

- **Example 04** replaces the cyclists with a stabilized shot at White Sands. Install [ComfyUI ProPainter Nodes](https://github.com/daniabib/ComfyUI_ProPainter_Nodes) and restart ComfyUI. ProPainter downloads its weights on first use. The [cyclists workflow](https://github.com/bardisty/comfyui-filmcomp/blob/v0.9.1/examples/04_remove_cyclists_from_a_moving_shot.json) and [its clip](https://github.com/bardisty/comfyui-filmcomp/raw/v0.9.1/examples/media/nyhavn_cyclists.mp4) remain available in 0.9.1.
- **Example 05** uses Claude by default. Put your Anthropic API key in `ComfyUI/user/anthropic_api_key.txt`. The two prompts for the sample shot cost about 15 to 25 cents and send the repainted frame, a contact sheet and any reference photo to Claude. To keep images local, set `provider` to the local LLM on both prompt writers and enable **Local prompt LLM** with `Ctrl+B`. This uses Qwen3-VL 8B (10.6 GB). Saved workflows keep their existing prompts.

### New

- **Example 04** tracks the person and shadow separately with SAM 3.1. In the White Sands test, Temporal Clean Plate recovered 74% of the masked area from other frames. ProPainter fills the remaining gaps and is skipped when the plate is complete. [Compare the results](https://github.com/bardisty/comfyui-filmcomp/blob/v0.9.2/README.md#04-remove-a-person-and-their-cast-shadow) on the ridge behind the walker.
- **Example 05** lets you describe who to replace in group 03 and what they do in group 06. Preview each prompt before rendering. Turn off **Change: refine the face** to skip the face prompt and the face pass.
- **Comfy Registry** now includes a short summary of each new release and a link to the full notes.

## 0.9.1: Examples 05 and 06 work with MiniMax H3 Pro 0.9.0

Examples 05 and 06 work again with MiniMax H3 Pro 0.9.0. Reopen Examples 01 to 06 and 08 to use less memory on large clips. Examples 01, 04, 05, 06 and 08 keep the original resolution in the master. Example 02 writes a continuation prompt from your idea and the last frame. It sends both to Claude by default, or you can use Qwen3-VL 8B locally.

### Before you update

- **Examples 01 to 06 and 08** have new wiring. Reopen them from the template browser after updating. Saved copies keep their old wiring. If the browser still shows an old template, drag the updated JSON from FilmComp's `examples` folder onto the canvas.
- **Examples 02, 05 and 06** now require [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later.
- **Example 02** sends the clip's last frame and your idea to Claude by default. Each new prompt costs a few cents. Put your Anthropic API key in `ComfyUI/user/anthropic_api_key.txt`. To write prompts locally, set `provider` to the local LLM and enable **Local prompt LLM** with `Ctrl+B` before running. It uses Qwen3-VL 8B (10.6 GB).

### Fixed

- **Examples 05 and 06** now use the renamed Sampling Preset in MiniMax H3 Pro 0.9.0. To fix a saved copy, select `Hi-res pass: Turbo LoRA, 4 steps` on the four-step Sampling Preset node.
- **Working Resolution** no longer darkens 8-bit footage by one or two levels on the 0–255 scale. The fix also applies to the film outside the edited area when **Write Video** exports at source resolution.

### New

- **Example 02** writes the H3 prompt from the last frame and a sentence or two in `idea`. Describe which way the subjects and camera are moving, since the prompt writer sees only that frame. **Canvas & Timing** sets the render size from the clip's aspect ratio.
- **Examples 01 to 06 and 08** use **Working Resolution** to limit the short edge of the film to 1080 pixels during processing. This reduces memory use on large clips and leaves smaller clips at their own size. Example 03 keeps the generated shot at full size.
- **Examples 01, 04, 05, 06 and 08** write the master at the original clip's resolution. On a 4K shot, only the edited area scales back up. It can look softer than the surrounding film.
- **Write Video** can now export at source resolution without a camera track. Connect `source` from Working Resolution and a `coverage` mask of everything you changed. Connect `track` only if the mask is on a stabilized canvas. If the render is shorter than the source, the master ends with the render.

## 0.9.0: Examples open with their footage in place

Examples 01 to 08 now open with their footage in place. FilmComp copies each example's clips into ComfyUI/input/ when the workflow opens and never replaces a file already there. Example 09 needs MiniMax H3 Pro 0.9.0 or later, so update that pack first. Match Film Look now matches saturation hue by hue when color_strength is above 0, so those shots can look slightly different. At the default of 0 the output is unchanged.

### Before you update

- **Example 09** needs [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later. Update that pack before you open Example 09. The example now uses H3 Pro's renamed Sampling Preset (`Hi-res pass: Turbo LoRA, 4 steps`) and the new `enabled` switch on its two prompt writers, which older H3 Pro versions don't have.
- **Match Film Look** workflows that set `color_strength` above 0 can look slightly different because the node now matches saturation hue by hue. At the default of 0, the output is bit-identical to before.
- **Example footage** now ships with FilmComp, so the package is about 27 MB larger.

### New

- **Examples** open with their footage in place. For Examples 01 to 08, FilmComp copies each example's clips, and Example 05's photo, into `ComfyUI/input/` as the workflow opens. FilmComp never replaces a file already in `ComfyUI/input/`, and it copies nothing for a saved copy whose loader now names your own file. MiniMax H3 Pro 0.9.0 copies Example 09's clip (Example 09 mirrors that pack's Example 12).

### Fixed

- **Match Film Look** now matches saturation hue by hue when `color_strength` is above 0, instead of applying one gain to the whole shot. Before, a single gain could push colors toward gray even when the render already had them right. On Example 08's film and render at `color_strength` 1, the teal dress's chroma is 15.6 in the film, was 11.3 with one gain in 0.7.0 and 0.8.0, and is 15.0 now. The report's `Color:` line lists hue gains that differ from the overall gain (for example, `by hue: cyan x0.68`) and marks any held at the saturation limit `(limited)`.
- **Film Grain Match** warns in `grain per frame` mode when frames are too small to tell grain from the picture's shading (under about 160 pixels on the short side, at the scale used to measure grain), and suggests switching to moving-grain mode. The output is unchanged. Separately, percentages in the report now follow the rounded numbers printed beside them, so equal numbers always read the same.
- **Write Video** warns when an element's `matte` reaches past the coverage at source resolution, where the alpha is cut and the edge shows the plate. The report shows how much of the alpha the written file loses, and the `matte` tooltip says to keep the matte inside the coverage. The written file is unchanged.

## 0.8.0: Topaz Video Upscale moves to its own pack

Topaz Video Upscale has moved out of FilmComp into its own pack, Topaz API (own key). If a saved workflow uses it, install that pack from ComfyUI-Manager and replace the node. The inputs and API key setup are the same. Other saved workflows load and run as before.

### Before you update

- **Topaz Video Upscale** is no longer part of FilmComp. It's now **Topaz API: Video Upscale** in its own pack, [Topaz API (own key)](https://github.com/bardisty/comfyui-topaz-api). If a saved workflow uses it, install Topaz API from ComfyUI-Manager and replace the node. The inputs and the API key setup are the same, and none of the examples use it.
- Otherwise, saved workflows load and run as before.

## 0.7.0: Match Film Look matches the film's color

Match Film Look has a new color_strength input that matches the film's color cast and saturation in each tone. It's off (0) by default. Newly placed Replacement Composite, Match Film Look and Match Motion Blur nodes start at grain 0, soften 0 and shutter 0.5, while saved workflows keep their values. Reload examples 02, 03, 05, 07 and 08 to get the new shutter. If Track Camera now stops on a shot that tracked before, use the similarity model.

### Before you update

- Newly placed **Replacement Composite**, **Match Film Look** and **Match Motion Blur** nodes start at `grain` 0, `soften` 0 and `shutter` 0.5, the values the README's finishing recipe uses. Saved workflows keep their values. Raise `grain` to 1 when no Film Grain Match runs after Replacement Composite, and set `soften` to -1 when no Match Film Optics follows Match Film Look.
- Reload examples 02, 03, 05, 07 and 08 to get Match Motion Blur's new `shutter` of 0.5, a 180-degree film shutter. Saved copies keep 0.2, which leaves fast hands nearly as crisp as the render. Example 09 keeps its 0.25.
- If **Track Camera** now stops on a shot that tracked before, usually a very wide pan with the homography model, track it with the `similarity` model.

### New

- **Match Film Look** has a `color_strength` input that matches the film's color cast in each tone, and its saturation, after the tone curve. It's off (0) by default. On the Paris example at `1`, the render's mean chroma went from 12.9 to 7.3, against the film's 7.1. The cast and the saturation change are limited, so a reference shot in different light can't repaint the render. The report's `Color:` line shows what was applied. Luma doesn't change, and clipped whites stay neutral.

### Fixed

- **Film Grain Match** adds the film's grain strength on small frames, under about 160 px on the short side, in its default moving-grain mode. Before, it added up to twice as much. A film reference with the render's long edge but another shape is no longer resampled to its own size, which made each of its frames about 100 times slower to measure.
- **Track Camera** stops with an error naming the frames when a fit sends a corner of the frame to or past infinity. Before, it made a huge or wrong stabilized canvas. Stabilize, Restore Camera Move, Composite to Source Resolution, Clean Static Area and Write Video check tracks the same way.
- **Match Motion Blur**'s tooltip says what a rerun on a fast hand move showed: at 0.5 the hand smears like film and the face keeps 99% of its fine detail. The old advice to stay near 0.2 came from a bug that 0.6.0 fixed.
- **Person Crop** and **Inpaint Crop** describe their canvas for any video model: sides in multiples of 32, and an area of at most 1.75 times the short edge squared. **Crop a Fixed Box** says it scales to the size you set.

## 0.6.0: Write Video delivers elements with alpha

Write Video can now write elements with alpha. Choose the ProRes 4444, 10-bit + alpha (.mov, element) format and connect a mask to the new matte input. Reload examples 01 and 06, which now change only the edited area and keep the rest of the frame as the original film. The new inputs are optional and default to the old behavior, so other saved workflows run as before.

### Before you update

- Reload examples 01 and 06. They now change only the edited area and keep the rest of the frame as the original film. Before, neither kept any pixel of the original.
- If Inpaint Crop's `box` feeds Crop With Box, Crop With Box now pads its clip to Inpaint Crop's own length (VOID's 8k-3 frames) instead of MiniMax H3's 17k+5.
- Otherwise, saved workflows load and run as before. The new inputs are optional and default to the old behavior.

### New

- **Write Video** writes elements. Choose the new `ProRes 4444, 10-bit + alpha (.mov, element)` format and connect a mask to the new `matte` input, for example Restore Camera Move's mask. The matte is written as straight alpha, ready for grading or compositing in Resolve, Nuke or After Effects.
- **Person Crop**, **Crop a Fixed Box** and **Inpaint Crop** have a `frame_grid` input that pads clips to the frame counts of MiniMax H3, VOID, Wan / Hunyuan or LTX, or not at all. Each node defaults to the length it padded to before. **Crop With Box** pads like the node that made its box.
- **Inpaint Crop** has a `single_object` input. Turn it off to box every object in the mask instead of one. Left on, the report warns when other objects fall outside the box and aren't removed.

### Fixed

- **Film Grain Match** without a `region` grains every frame of the render, whatever the film reference's length and size. Before, the output stopped at the film's last frame, and a film of another size was an error. Grain also no longer lifts the blacks of dark renders.
- **Match Motion Blur** no longer blurs the background a moving object has just left, and its memory use no longer grows with clip length.
- **Track Camera**'s report warns about frames whose fit failed or that too few features agree with, and its residual covers only reliable frames. The camera path it tracks hasn't changed.
- **Temporal Clean Plate**'s moving-camera report separates fully recovered pixels from partly recovered ones, which are blended with the original. Before, it counted both as filled.
