<h1 id="top" align="center">
  <img src="docs/images/social_preview.png" width="880" alt="FilmComp — Film compositing nodes for ComfyUI">
</h1>

<p align="center">
  <a href="#installation">Install</a> &emsp;
  <a href="#quick-start">Quick start</a> &emsp;
  <a href="#examples">Examples</a> &emsp;
  <a href="#recipes">Recipes</a> &emsp;
  <a href="#nodes">Nodes</a> &emsp;
  <a href="#tips">Tips</a> &emsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

**FilmComp** is a set of ComfyUI nodes for blending generated video into real film. Remove traffic, replace a performer, or extend a shot with a render from any model. Match the original camera movement, color, lens softness, shutter blur, and grain, then export a 10-bit master.

<p align="center">
  <img src="docs/images/before_after.webp" alt="Two before-and-after wipes from 1959 freeway footage. Passing cars disappear on the left. A generated continuation takes on the film’s look on the right."><br>
  <em><a href="#01-remove-traffic-from-a-film-shot">Remove traffic</a> (left) &emsp; <a href="#03-finish-a-generated-shot">Match a render to 16 mm film</a> (right)</em>
</p>

## Installation

<a name="requirements"></a>

FilmComp requires **ComfyUI 0.47.4 or newer** and **Python 3.10 or newer**.

<a name="comfyui-manager"></a>

In **ComfyUI-Manager**, search for **FilmComp**, install it, and restart ComfyUI.

<a name="manual-install"></a>

<details>
<summary>Install manually with Git</summary>

Run these commands from the folder containing `ComfyUI`, using ComfyUI's Python environment. Restart ComfyUI when the install finishes.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bardisty/comfyui-filmcomp.git
python -m pip install -r comfyui-filmcomp/requirements.txt
```

</details>

<details>
<summary>If ComfyUI-Manager flags the pack</summary>

The Comfy Registry's automated scanner occasionally flags FilmComp. Manager allows flagged packs when ComfyUI listens only on localhost (the default). If you use a network address such as `--listen 0.0.0.0`, install manually or add `filmcomp` to `nodepack-whitelist.list` next to Manager's `config.ini`.

</details>

## Quick start

**Finish a shot without downloading any models.** Example 03 pairs a 1959 film scan with a pre-rendered MiniMax H3 continuation.

1. In ComfyUI's template browser, open **03 Finish a generated shot** under **filmcomp** (**comfyui-filmcomp** for Git installs). Opening it copies the film scan and the render into `ComfyUI/input/`. You can also download the [workflow JSON](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/03_finish_a_generated_shot.json) and drag it onto the canvas.
2. Press **Run**. Compare the green previews after each pass to see how the black level, edge softness, and motion blur change.
3. Open `ComfyUI/output/filmcomp_examples/` for the **ProRes 422 HQ master** and **H.264 review copy**. Check the moving grain on the master at full size. The previews lose fine grain.

To try your own footage, change the two blue video loaders and turn `auto_detect` back on in **Match Film Optics** and **Film Grain Match**. If you have a render but no film reference, start with [Example 07](#07-add-film-grain-to-a-generated-shot).

## Examples

Choose a workflow by the shot you want to work on. All examples use public-domain footage. Times are from an RTX 5080.

| # | Workflow | What you need beyond FilmComp | Time |
| --- | --- | --- | ---: |
| 01 | [Remove traffic](#01-remove-traffic-from-a-film-shot) | SAM 3 | 190 s |
| 02 | [Continue a film shot](#02-continue-a-film-shot-with-minimax-h3) | MiniMax H3, MiniMax H3 Pro, Claude or Qwen3-VL 8B | 130 s |
| 03 | [Finish a generated shot](#03-finish-a-generated-shot) | **Nothing extra** | 70 s |
| 04 | [Remove a person and their cast shadow](#04-remove-a-person-and-their-cast-shadow) | SAM 3.1, ComfyUI ProPainter Nodes | 48 s |
| 04b | [Fill the gaps with VOID](#04b-fill-the-gaps-with-void) | SAM 3.1, VOID models | 146 s |
| 05 | [Replace a person](#05-replace-a-person) | MiniMax H3, SAM 3.1, MiniMax H3 Pro, Photo Finish, KJNodes | 436 s with face pass |
| 06 | [Change a freeway sign](#06-change-a-sign-in-a-moving-shot) | MiniMax H3, SAM 3, MiniMax H3 Pro, KJNodes | 330 s |
| 07 | [Add grain without a reference](#07-add-film-grain-to-a-generated-shot) | **Nothing extra** | 20 s |
| 08 | [Composite a saved replacement](#08-composite-a-replacement-render) | SAM 3 | 160 s |
| 09 | [Replace a character and refine the face](#09-advanced-character-replacement-with-minimax-h3) | MiniMax H3, SAM 3.1, MiniMax H3 Pro, KJNodes, Claude or Qwen3-VL 8B | Varies with face pass |

Open a template or drag its downloaded JSON onto the canvas, and read the **Start here** note on the left. Opening an example copies its footage into `ComfyUI/input/` (MiniMax H3 Pro copies Example 09's clip). ComfyUI prompts for missing models, or you can [download the weights manually](#models). Install any extra node packs listed in the example before running it.

You can load your own 1080p or 4K footage. Examples 01 to 06 and 08 scale clips over 1080p down with [**Working Resolution**](#output), because full-size 4K frames can fill your memory. Where the original film stays in the shot (01, 04, 04b, 05, 06, and 08), **Write Video** puts only the changed area back on the full-size film, so a 4K clip gives a 4K master. The changed area itself is made at the working size and scaled up. Examples 03 and 07 keep a generated shot at its own size, because that shot is what you deliver.

<details>
<summary>Workflow colors and preview shortcuts</summary>

| Node color | What it does |
| --- | --- |
| **🔵 Blue** | Adjust these settings for your own shot. |
| **🟢 Green** | Check temporary previews and comparisons. Toggle with `Ctrl+M`. |
| **🔴 Red** | Save files to the output folder, including masters and review copies. |
| **🟠 Orange** | Run the sampler to generate or refine the result. |
| **⚫ Black** | Load models and weights. |
| **⚙️ Gray** | Process frames or route data between steps. |
| **🟤 Brown** | Read setup instructions and troubleshooting tips. |

To check one stage, select a preview and choose **Execute to selected output nodes** in the bar above it.

</details>

### 01 Remove traffic from a film shot

[**Workflow JSON**](examples/01_remove_traffic_from_a_film_shot.json) &emsp; [traffic.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/traffic.mp4)

![The 1959 shot with passing cars, next to the result with the traffic removed](docs/images/example_traffic.webp)

SAM 3 tracks the cars as the camera drifts up to **77 px**. **Track Camera** and **Stabilize** hold the background still so **Clean Static Area** can rebuild the road from frames where it's visible. **Restore Camera Move** puts the drift back, and **Film Grain Match** adds moving grain inside the repair. The rest of the frame stays untouched.

<details>
<summary>See how the cleanup nodes connect in ComfyUI</summary>

This view shows the path from the car masks to **Film Grain Match**. The full workflow also includes the video loader, SAM 3 model and prompt, cleanup region, previews, and **Write Video**.

<img src="docs/images/example_workflow.webp" width="880" alt="SAM 3 car masks feed camera tracking, stabilization, cleanup, and motion restoration. The masks grow by 24 pixels before grain matching.">

</details>

### 02 Continue a film shot with MiniMax H3

[**Workflow JSON**](examples/02_continue_a_film_shot_with_h3.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4)

![The end of the 1959 shot cutting into its continuation: the raw H3 render vs. the same frames finished with FilmComp](docs/images/example_continue.webp)

MiniMax H3 generates the next few seconds from the last frame of the 1959 convertible shot. **Match Film Look**, **Match Motion Blur**, and **Film Grain Match** smooth the cut from film into the continuation.

For your own clip, describe what happens next in a sentence or two. MiniMax H3 Pro's **Context-IR Prompt** looks at the clip's last frame and writes the full H3 prompt from your idea, and **Canvas & Timing** sets the render's size from the clip's shape. The writer can't see the rest of the clip, so say which way people, cars, and the camera are moving.

**Requires** the models from ComfyUI's H3 image-to-video template, [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later, and an Anthropic API key in `ComfyUI/user/anthropic_api_key.txt`. A prompt costs a few cents, and the request includes the clip's last frame. To write it locally instead, switch **provider** to the local LLM and enable **Local prompt LLM** with `Ctrl+B`.

### 03 Finish a generated shot

[**Workflow JSON**](examples/03_finish_a_generated_shot.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible_h3_render.mp4)

Use a saved H3 render of the shot in [Example 02](#02-continue-a-film-shot-with-minimax-h3) to [try the finishing passes](#quick-start) without running H3. Watch the reflections on the car and the edges of the road as you compare the previews. **Match Film Look** sets the blacks and highlights, **Match Film Optics** matches edge softness, and **Match Motion Blur** adds shutter blur. Grain goes on last.

<details>
<summary>How closely did the continuation match the film?</summary>

The raw H3 render had **20–31%** of the film's moving grain across darks, midtones, and highlights. **Film Grain Match** brought it to **92–109%**. The dashed line marks the original film in each tonal range.

![Moving grain as a percentage of the original. Darks went from 31% to 109%, midtones from 20% to 92%, and highlights from 22% to 96%.](docs/images/grain_by_tone.jpg)

In [Example 02](#02-continue-a-film-shot-with-minimax-h3), **Match Film Look** raised the black point from 0.023 to the film's 0.032. Its 1.9 px blur brought the ratio of fine to coarse detail from 0.70 to the film's 0.50. Example 03 leaves `soften` at `0` and gives that job to **Match Film Optics**.

</details>

### 04 Remove a person and their cast shadow

[**ProPainter workflow**](examples/04_remove_a_person_and_their_cast_shadow.json) &emsp; [**VOID workflow**](examples/04b_remove_a_person_and_their_cast_shadow_with_void.json) &emsp; [white_sands_walker.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/white_sands_walker.mp4)

![A walker at White Sands, the person and shadow masks, the gaps in the clean plate, and the finished shot of the empty landscape.](docs/images/example_shadow.webp)

**ProPainter** was faster and used less GPU memory on this shot. [Example 04b](#04b-fill-the-gaps-with-void) uses ComfyUI's built-in **VOID** nodes, so FilmComp is the only custom node pack you need. [Compare speed and image quality](#white-sands-benchmark).

For **ProPainter**, install [ComfyUI ProPainter Nodes by daniabib](https://github.com/daniabib/ComfyUI_ProPainter_Nodes) and restart ComfyUI. The pack downloads its weights on first use. Both workflows use [SAM 3.1](#models).

One person walks across the sand at White Sands National Park. In group 02, two **SAM 3** tracks look for `person` and `shadow`, each with `max_objects` set to 1. Watch the yellow overlay from the walker's boots to the far end of the shadow. Combining the masks keeps the shadow out of the sand that **Temporal Clean Plate** borrows from other frames.

The bundled clip is already stabilized. With `camera` set to `locked off`, **Temporal Clean Plate** searches all 60 frames without tracking camera motion. In our run it recovered 74% of the removal area. Compare the previews in group 03. Part of the sand stays in shadow for the entire shot. The second preview marks that strip and the other gaps in yellow.

**ProPainter** sees the whole sequence. **Image Composite Masked** pastes only the yellow areas back onto the plate, so the rest keeps its detail. If the shot has no gaps, **Mask Present** and **If/Else Switch** skip ProPainter.

**Watch the notch in the ridge and the shrubs below it.** On the left, ProPainter fills the entire removal area. On the right, FilmComp recovers the ridge from nearby frames, keeping its outline steadier and the shrubs sharper. Both runs start with the same person and shadow masks and use the same ProPainter settings at 640×360.

![Close-up of the same frames at White Sands. The ridge softens with ProPainter alone on the left and stays more defined with FilmComp and ProPainter on the right.](docs/images/example_shadow_ridge.webp)

**For your own shot**, adjust `grow` to cover the fringe around a good mask. This example adds 42 pixels to catch the walker's windblown hair. If the whole shadow is missing, try a more specific prompt or connect a tracked or hand-drawn shadow mask to **source** on **Remove both together**. Raising the object limit on the person track can pick up a second person.

For a pan or tracking shot, set `camera` to `moving` and adjust `search_frames`. The gap mask also catches partial repairs where more than 1% of the original remains inside the removal area.

#### 04b Fill the gaps with VOID

Open the [**VOID workflow**](examples/04b_remove_a_person_and_their_cast_shadow_with_void.json), accept the [model downloads](#models) and press **Run**. ComfyUI may prompt for both VOID checkpoints even when refinement is off.

The clip, SAM tracks and clean plate are the same as in 04. VOID sees the whole plate. Group 07 keeps its output only in the gaps marked yellow in group 03 and a narrow feathered border. It skips VOID if the plate is complete and saves the master and review copy in `output/filmcomp_examples/`.

Start with **one pass**. If the fill flickers, turn on **Run the refinement pass** in group 06. It uses RAFT optical flow from the first pass to guide a second render.

For your own clip, match **VOID working size** in group 04 to the shot's aspect ratio and describe the empty scene in group 05. The workflow repeats the last frame and mask to reach a length VOID supports, then trims the output. The 60-frame sample goes through VOID as 61 frames and comes back as 60.

#### White Sands benchmark

Both workflows removed the walker and shadow. **FilmComp + ProPainter took about a third of the time** and preserved the ridge about as well as FilmComp + VOID. Lower ridge error means a closer match to the original footage.

| # | Workflow | Time | Peak GPU memory | Ridge error ↓ |
| --- | --- | ---: | ---: | ---: |
| 04 | FilmComp + ProPainter | 48 s | 8.8 GiB | 0.47 |
| 04b | FilmComp + VOID, pass 1 | 146 s | 15.1 GiB | 0.54 |

We timed one run per workflow on a 16 GiB RTX 5080 with ComfyUI 0.49.3. Both runs tracked the person and shadow across 60 frames, built the plate, filled at 640×360 and wrote a 1600×900 ProRes master and H.264 review copy. Only the SAM checkpoint and its two text prompts were cached. Peak memory is total GPU memory in use, sampled every 0.6 seconds.

VOID used 30 steps, CFG 6 and seed 43. A repeat with the VOID models and prompts cached took **134 s**. With pass 1 cached, refinement and export took **112 s** and ridge error changed from 0.54 to 0.55.

<details>
<summary>Watch all four results and see how we measured the ridge</summary>

Watch the notch in the ridge and the shrubs below it. All four runs start with the same person and shadow masks, grown by 42 pixels. The top row fills the entire mask. The bottom row uses **Temporal Clean Plate** first.

![Matching crops of the White Sands repair. ProPainter is on the left and VOID on the right. Both preserve more of the ridge and shrubs with FilmComp in the bottom row.](docs/images/example_shadow_four_way.webp)

As the walker moves, the ridge comes into view. For each pixel covered by the grown mask on the ridge, we compared the repair with the average of the frames where that pixel was clear. We required at least four clear frames and used the same locations for every run. **Ridge error** is the mean absolute difference in 8-bit luma levels. It tells us nothing about the sand that stayed in shadow for the entire shot.

| Inpainting without the clean plate | Mask | Ridge error ↓ |
| --- | --- | ---: |
| ProPainter | Person and shadow, grown 42 px | 2.21 |
| VOID, pass 1 | Person and shadow, grown 42 px | 1.79 |
| VOID, pass 1 | Person and shadow, no growth | 1.41 |
| VOID, pass 1 | Person only, no growth | 1.43 |

VOID removed the long shadow even with just the person mask. A separate timing run of that setup took **120 s** and peaked at **14.5 GiB**. It tracked one subject and saved only a 640×360 MP4, so its time is not directly comparable to the two master exports. The FilmComp workflows track the shadow separately to keep shadowed sand out of the clean plate.

</details>

### 05 Replace a person

[**Workflow JSON**](examples/05_replace_a_person.json) &emsp; [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage.mp4) &emsp; [garage_mechanic.jpg](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/garage_mechanic.jpg) (optional photo)

![The 1950 carriage ride with the young man, next to the result with an older man in his place](docs/images/example_replace.webp)

Replace the young man on a 1950 Paris carriage ride with an older man while keeping the woman beside him and the moving street intact. To try the [same compositing recipe](#replace-a-person) with a saved render, skip to [Example 08](#08-composite-a-replacement-render).

**Requires** [MiniMax H3 models, the Viggle Remake swap LoRA and SAM 3.1](#models), [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later, [Photo Finish](https://github.com/bardisty/comfyui-photo-finish), [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) for Set and Get, and an Anthropic API key in `ComfyUI/user/anthropic_api_key.txt`. The two prompts for this shot cost 15 to 25 cents, and the requests include the repainted frame, a contact sheet of the shot and, when you use one, the photo. To write them locally instead, switch **provider** to the local LLM on both prompt writers and enable **Local prompt LLM** with `Ctrl+B`.

1. H3-Image repaints a single reference frame.
2. MiniMax H3 Pro's **Remake Prompt** looks at the repaint and the shot, and writes the Viggle Remake prompt from a sentence saying who is replaced.
3. **Remake Chunked Sampler** uses Viggle Remake's swap LoRA to carry the repaint through the shot. The frame selected in group 02 sets the keyframe pin in group 03.
4. **Replacement Composite** puts the new man back onto the footage.
5. An H3 `ref2va` pass refines his face. MiniMax H3 Pro's **Context-IR Prompt** writes its prompt from a sentence or two saying what he does. Turn off **Change: refine the face** to skip it.

<details>
<summary>Use a reference photo or inspect the face pass</summary>

In group 02, turn on **Change: use a photo of the new person**. Load a clear photo of a man or try the included 1943 Kodachrome of a garage mechanic. H3-Image matches the person to the shot's lighting, focus, and grain. The face pass uses the photo as an extra reference, and its prompt writer looks at it too.

The Paris clip fits one 124-frame window. Group 03 uses a six-step swap at 640×480. FilmComp fits the result to the 1024×768 plate for compositing. Both modes use the same `idea` in **Remake Prompt** and **Context-IR Prompt**, because it refers to the pictures instead of describing him. A longer shot is split into windows, and each one gets its own prompt. To edit a prompt by hand, paste it into `idea`: a finished prompt is used as it is.

To inspect the tracked head, moving crop, or raw face render, select the corresponding muted green preview and press `Ctrl+M`. Mute these previews again when skipping face refinement.

</details>

### 06 Change a sign in a moving shot

[**Workflow JSON**](examples/06_change_a_sign_in_a_moving_shot.json) &emsp; [freeway_sign.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/freeway_sign.mp4)

![The 1959 freeway sign reading Pasadena and Harbor Freeway, next to the result reading Hollywood and Ventura Freeway](docs/images/example_sign.webp)

Change “Pasadena / Harbor Freeway” to “Hollywood / Ventura Freeway” while keeping the sign fixed to its supports. The [moving-camera recipe](#regenerate-a-region-on-a-moving-camera) stabilizes the sign for editing. MiniMax H3 Pro's **Region Hi-Res Latent** handles the high-resolution pass.

**Requires** [MiniMax H3 models and SAM 3](#models), [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later, and [KJNodes](https://github.com/kijai/ComfyUI-KJNodes).

### 07 Add film grain to a generated shot

[**Workflow JSON**](examples/07_add_film_grain_to_a_generated_shot.json) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible_h3_render.mp4)

Run **Match Motion Blur**, then **Film Grain** with the `16 mm color, 1950s (measured)` stock. This uses the same render as [Example 03](#03-finish-a-generated-shot), so you can compare grain from a stock preset with grain measured from the original film. Try a smaller gauge for coarser, stronger grain.

### 08 Composite a replacement render

[**Workflow JSON**](examples/08_composite_a_replacement_render.json) &emsp; [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage.mp4) &emsp; [paris_carriage_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage_render.mp4)

![The original 1950 carriage ride, the raw Viggle-Animate render, and the new man composited onto the real film](docs/images/example_composite.webp)

This example uses a saved render from the earlier Viggle-Animate version of Example 05 in photo mode. The replacement model redrew the whole frame, making the woman and the Paris street in the middle image warmer and more saturated than the 1950 film on the left.

1. SAM 3 tracks people in both clips.
2. **Pick Tracked Person** isolates the new man.
3. **Replacement Composite** fits the matte to his outline and matches his color and sharpness to the film. The woman and street stay untouched.
4. **Match Motion Blur** and **Film Grain Match** finish only the area inside that matte.

To use your own clip from Wan Animate, VACE, or another model, load it in place of the included render and update the SAM 3 prompts for whoever you're replacing. It follows the [Replace a person](#replace-a-person) recipe without the optional face refine, and requires only FilmComp and the SAM 3 checkpoint.

### 09 Advanced character replacement with MiniMax H3

[**Workflow JSON**](examples/09_advanced_character_replacement_with_minimax_h3.json) &emsp; [dancer_1949.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/dancer_1949.mp4) &emsp; [Watch the finished composite](docs/images/santa_filmcomp.mp4)

![The replacement matte in yellow and the finished Santa](examples/09_advanced_character_replacement_with_minimax_h3.jpg)

Replace a dancer with Santa while keeping the original camera movement. This builds on [Example 05](#05-replace-a-person) and [Example 08](#08-composite-a-replacement-render). [MiniMax H3 Pro Example 12](https://github.com/bardisty/comfyui-minimax-h3-pro#12-composite-santa-back-into-the-film) covers the same workflow's swap and high-resolution settings.

**Requires** FilmComp 0.4.0 or later, [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later, [KJNodes](https://github.com/kijai/ComfyUI-KJNodes), and the [models for Example 09](#models). Restart ComfyUI after updating. Check for the `cleanup` output on **Temporal Clean Plate** in group 08 and the `face_mask` input on **Detail Composite** in group 13.

> [!IMPORTANT]
> By default, the prompt writers send sample frames and reference images to **Claude** at Anthropic. [Set up credentials](https://github.com/bardisty/comfyui-minimax-h3-pro#credentials) before running. API charges may apply. To keep the images local, switch both writers to Qwen3-VL before pressing **Run**.

<details>
<summary>Write prompts locally with Qwen3-VL</summary>

1. Put [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`.
2. In 05, select **Optional local writer** and press Ctrl+B to enable it.
3. Set `provider` to `local LLM (llm input)` on both prompt writers in 05 and 11.

</details>

<details>
<summary>Adapt the workflow to your footage and export at source resolution</summary>

**Try another shot**

1. In 01, load one short, continuous take at a constant frame rate. A mostly static background with small camera shifts works best. Check timing if the clip isn't 24 fps.
2. Replace the sentence in **Change the character here**. For example, “Turn the man leaning on the tree into a park ranger.”
3. Pick a clear reference frame, counting from zero. This sets the camera reference, repaint, swap pin, head reference and comparison frame.
4. Turn off **Replace ground and shadow** and **Use face exclusions** until you've adapted the ground matte in 09 and the frame ranges in 13. Set **Match monochrome print** independently for your footage.
5. Choose a new output prefix in 16.

**Working resolution and delivery**

- **Working resolution** sets the short edge during decode. At the default 720p, 16:9 footage at 1080p or UHD becomes 1280x720 for tracking, generation and previews. Several frame batches share memory, so try 480p or a shorter take if memory is tight.
- `prevent_upscaling` keeps smaller clips at their original size. The dancer stays at 640x480.
- `deliver_at_source_resolution` makes the writer reread larger originals one frame at a time for the master and review copy. The original background stays intact outside the replacement, cleanup and enabled ground mask. Generated regions retain working-size detail. Keep the source available until both files finish writing. Turn this setting off for working-size exports.

</details>

<details>
<summary>Inspect the composite and troubleshoot face refinement</summary>

Read across each row. Matching Set and Get names carry data between sections.

- **02 to 06** track the performer, stabilize the plate, repaint one frame and write the swap prompt from the footage and repaint. Check the removal mask and the raw render.
- **07 to 09** align the render and reconstruct exposed background with **Temporal Clean Plate**. The 1949 lawn in 09 replaces the dancer's cast shadow with Santa's. With the blend off, check the original ground for leftover shadows.
- **10 to 14** track the head and refine the face before blur and grain.
- **15 to 16** restore camera motion, match blur and grain inside the replacement mask and export with sound. **Match monochrome print** applies monochrome print matching across the shot.

**Inspect the composite and face pass**

Select a muted green player and press Ctrl+M to enable it.

| Section | What to inspect |
| --- | --- |
| **08a** | Watch the clean plate without the character. Compare the yellow cleanup and figure overlays. Cleanup follows the original performer and can extend beyond the replacement. |
| **10a** | Check the yellow head and face overlays, the moving crop and the grayscale refinement strength. |
| **12a** | Play the raw hi-res crop alone or compare the original crop on the left with the hi-res result on the right. The synchronized view uses extra memory. |
| **13a** | Watch the shot before finishing and inspect the blend weight. Black preserves the base composite. |
| **14** | Compare the same reference frame before (A) and after (B) face refinement, before blur and grain. |

**If A and B look identical**

- Check **Refine face** in 01. Turning it off skips face tracking, the close-up prompt and the hi-res pass even with previews enabled. The swap prompt still runs and the preview shows the base composite.
- Check the tracks in 10. The whole head guides the crop and the visible face guides the blend. If the tracker picks a bystander, set **Head** to four objects. The mask intersection filters out heads outside the replacement.
- Check **Face exclusions / frame ranges** in 13. The dancer preset skips five back-facing turns. Excluded frames and empty face mattes keep the base composite.
- Check the `weight` output on **Detail Composite** at playback speed. It transfers fine luminance detail only where the face, pasted region and figure overlap. On small faces, the inset can leave little usable area.

</details>

### Models

[Example 03](#03-finish-a-generated-shot) and [Example 07](#07-add-film-grain-to-a-generated-shot) run without model downloads. For the others, accept ComfyUI's download prompt or use the **Examples** column to find the files for your workflow. Folder names are relative to `ComfyUI/models/`.

| File | Folder | Size | Examples |
|---|---|---|---|
| [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) | `checkpoints` | 1.7 GB | 01, 04, 04b, 05, 06, 08, 09 |
| [`void_pass1.safetensors`](https://huggingface.co/Comfy-Org/void-model/resolve/main/diffusion_models/void_pass1.safetensors) | `diffusion_models` | 11.1 GB | 04b |
| [`t5xxl_fp8_e4m3fn.safetensors`](https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors) | `text_encoders` | 4.9 GB | 04b |
| [`cogvideox_vae.safetensors`](https://huggingface.co/Comfy-Org/void-model/resolve/main/vae/cogvideox_vae.safetensors) | `vae` | 431 MB | 04b |
| [`void_pass2.safetensors`](https://huggingface.co/Comfy-Org/void-model/resolve/main/diffusion_models/void_pass2.safetensors) | `diffusion_models` | 11.1 GB | 04b (refinement) |
| [`raft_large_C_T_SKHT_V2-ff5fadd5.safetensors`](https://huggingface.co/Comfy-Org/void-model/resolve/main/optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors) | `optical_flow` | 21 MB | 04b (refinement) |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 02, 05, 09 |
| [`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | `loras` | 2.0 GB | 02 |
| [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | `vae` | 0.6 GB | 02, 05, 09 |
| [`qwen3vl_8b_fp8_scaled.safetensors`](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) | `text_encoders` | 10.6 GB | 02, 05, 09 (optional local prompts) |
| [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `text_encoders` | 15.7 GB | 02, 05, 06, 09 |
| [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) | `vae` | 2.8 GB | 02, 05, 06, 09 |
| [`minimax_h3_image_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 05, 06, 09 |
| [`minimax_h3_image_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors) | `vae` | 1.2 GB | 05, 06, 09 |
| [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 05, 06, 09 |
| [`minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors) | `loras` | 2.0 GB | 05, 06, 09 |
| [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) | `latent_upscale_models` | 0.7 GB | 06 |
| [`viggle_remake_swap_comfyui.safetensors`](https://huggingface.co/Viggle/Viggle-Remake/resolve/main/comfyui/viggle_remake_swap_comfyui.safetensors) | `loras` | 3.8 GB | 05, 09 |

### Source footage

- Examples 01, 02, 03, 06, and 07 use [*Freeway Driving*](https://archive.org/details/202248_Freeway_Driving) (Fass-Levy Films, 1959) from the Prelinger Archives.
- Examples 04 and 04b use a stabilized 1600×900 crop of [*White Sands Trackways Research Pt 1*](https://www.nps.gov/whsa/learn/nature/footprintsmedia.htm) at 16:19. Courtesy of the National Park Service.
- Examples 05 and 08 use [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window) (Kenneth Richter for Linjebuss, 1950), also from the Prelinger Archives.
- Example 05's photo mode and Example 08's render use [*Garage mechanic near Newark, N.J.*](https://www.loc.gov/pictures/item/2017878857/) (Marjory Collins for the Office of War Information, 1943), from the Library of Congress FSA/OWI color photographs.
- Example 09 uses [*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet, 1949) from the Prelinger Archives.

All five sources are in the public domain.

## Recipes

| Goal | Order of operations |
| --- | --- |
| [Match film optics](#match-film-optics) | Measure the reference → check edges and highlights → adjust the effect |
| [Replace a person](#replace-a-person) | Track both people → composite → refine the face → finish |
| [Regenerate a region](#regenerate-a-region-on-a-moving-camera) | Stabilize → clean → crop and regenerate → restore camera motion |
| [Finish a generated shot](#finish-a-generated-shot) | Match tone → match optics → add motion blur → add grain |

**Add grain last.** Any blur you apply afterward will soften the grain too. Nodes marked *(core)* come with ComfyUI.

### Match film optics

1. Connect the generated or composited frames to **images** and a scan from the same scene to **film**. Use one continuous take per input, in sRGB. The frames do not need to line up. For lens shifts, use the full camera framing so the center of the image is also the center of the lens.
2. Run with **auto_detect** on. The node samples up to eight frames from each input, fills in the six controls and switches **auto_detect** off. Adjust the values by eye or turn **auto_detect** back on for a new shot. Read the report for the render and reference estimates, then the correction applied. Pixel estimates use the analysis size in the report. Corrections use output pixels.
3. Check bright edges, saturated details and the corners at full size. Lower **strength** to mix back the original.

**For a replacement in the same shot**

- **measure_mask** chooses where to sample in both clips. Cover the original and replacement with room around their edges. Values above 0.5 select edge centers. Use a single mask or one per frame for both clips. A small region can leave too few edges to estimate lens shifts. Leave it disconnected for unrelated shots.
- **mask** limits where the correction appears. Leave room for halos. Connect the same mask to both inputs only if you want to measure and apply in the same area.
- **Film Grain Match** uses its own **region**. Outside it, the node restores pixels from **film**. Use the repaired plate there if earlier passes removed an actor or added shadows.

| Control | What to check |
| --- | --- |
| **red_shift** and **blue_shift** | Neutral edges near opposite corners. Each control moves one channel relative to green. Positive values move outward, measured in pixels at the corners. |
| **optical_softness** | Overall edge softness, including fine lines such as neon tubes. Adds blur in pixels across all channels. |
| **chroma_softness** | Color bleeding across an edge whose brightness stays sharp. Sets the additional blur in pixels. |
| **bloom** | A broad neutral glow around bright highlights. |
| **halation** | A tighter red-orange glow on the dark side of a bright edge. |

Set a control to zero to disable that effect. With **auto_detect** off, you can disconnect **film**. If detection succeeds for only some effects, the others reset to zero. If none can be measured, the frames and controls stay unchanged and **auto_detect** stays on.

Each effect needs consistent measurements in at least two thirds of the sampled frames in each clip. For fine edges, the node samples tiles at the smaller clip's resolution. Bloom and halation use a wider view capped at 960 pixels on the long edge. Motion blur and focus changes can affect the result. In [Example 03](#03-finish-a-generated-shot), **Match Film Look** handles tone with **soften** at its default of 0. **Match Film Optics** handles edge softness. Run grain last so the blur leaves it intact.

Automatic matching only adds missing effects. It skips unreliable measurements and leaves stronger existing effects alone. The estimates depend on scene content. A colored sign alone cannot establish that a lens splits colors, and an overexposed sky can hide the shape of a halo.

### Replace a person

1. **Track both clips.** Use **SAM3 Video Track** (core) on the original subject and again on the render. Connect the render track and original subject's mask to **Pick Tracked Person**. It selects the person who overlaps the original.
2. **Blend the replacement.** In **Replacement Composite**, connect the two subject masks to `original_mask` and `generated_mask`. Use `original_props_mask` for objects the original person holds or wears and `exclude_mask` for bystanders. Leave `grain` at `0` for now.
3. **Optionally refine the face.** Follow the head with **Person Crop** and use **Detail Strength Mask** to target features such as eyes and glasses. Refine at low denoise (`0.4` worked well), then use **Paste Crop** to put the crop and mask back in frame coordinates. Feed that mask to **Image Composite Masked** (core).
4. **Finish inside the matte.** Run **Match Motion Blur**, then **Film Grain Match**, both masked to the composite's matte.
5. **Export** with **Write Video**.

See [Example 05](#05-replace-a-person) for a working graph using H3-Image and Viggle Remake, and [Example 08](#08-composite-a-replacement-render) for steps 1, 2, 4, and 5 on an included render.

### Regenerate a region on a moving camera

![Example 01 step by step: stabilized canvas, SAM 3 car masks, Clean Static Area, and the restored, grained result](docs/images/recipe_region.jpg)

1. Run **Track Camera** with the target region masked out, then **Stabilize** with margins enabled so the region holds still without clipping frame edges.
2. Run **Clean Static Area** with per-frame SAM 3 masks to rebuild static background behind moving occluders (such as passing cars).
3. Subtract the cleaned area from your region using **MaskComposite** (core) so the generative model only redraws what's still missing.
4. Cut out the working region with **Crop a Fixed Box**, run your generative model, and stitch the output back with **Paste Crop**.
5. Run **Restore Camera Move** with the same track so the regenerated material moves with the original camera. Then run **Composite to Source Resolution** with the stabilized coverage, so the pixels outside the region stay the original film instead of being resampled twice.
6. Finish with **Match Motion Blur**, **Film Grain Match** (with `region` connected, so only the region gets grain), and **Write Video**.

[Example 01](#01-remove-traffic-from-a-film-shot) (shown above) skips steps 3 and 4 because it only removes traffic. Its cleaned area is the whole frame, so instead of **Composite to Source Resolution** it keeps the film through **Film Grain Match**'s `region`: the grown car masks. [Example 06](#06-change-a-sign-in-a-moving-shot) skips steps 2 and 3 because nothing crosses in front of the sign, and runs two H3 passes in step 4 (a half-size preview followed by MiniMax H3 Pro's Region Hi-Res Latent). It also skips **Film Grain Match**, since the `0.4`-denoise hi-res pass keeps the film's own grain.

### Finish a generated shot

![Example 03: the raw H3 render beside the same frame after Match Film Look, Match Motion Blur, and Film Grain Match](docs/images/recipe_insert.jpg)

1. **Set the output size.** If the render needs upscaling, options include RTX Video Super Resolution ([ComfyUI Nvidia VFX Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes)) and [Topaz API](https://github.com/bardisty/comfyui-topaz-api) with your own key.
2. **Match tone and optics.** Use a reference shot from the same film. Run **Match Film Look** with `soften` at `0`, then [Match Film Optics](#match-film-optics) for edge softness and lens effects.
3. **Add shutter blur and grain.** Run **Match Motion Blur**, then **Film Grain Match** with `region` disconnected for the whole shot. The reference can be shorter or a different size. The node scales the grain to the picture and processes every frame.
4. **Export** with **Write Video**.

[Example 02](#02-continue-a-film-shot-with-minimax-h3) uses **Match Film Look** for softness. [Example 03](#03-finish-a-generated-shot) uses the separate optics pass. For a shot **without a film reference**, follow [Example 07](#07-add-film-grain-to-a-generated-shot) and run **Match Motion Blur** followed by **Film Grain** with your choice of stock and gauge.

## Nodes

| Group | Use it to |
| --- | --- |
| [Camera](#camera-filmcompcamera) | Stabilize a shot, restore its motion, or put a proxy edit back on the source. |
| [Clean plates](#clean-plates-filmcompplate) | Rebuild a background and transfer a cast shadow. |
| [Cropping](#cropping-filmcompcrop) | Fit a moving subject or fixed region to a model's canvas and paste it back. |
| [Mattes](#mattes-filmcompmatte) | Isolate one person, control refinement, or skip a pass when the subject is absent. |
| [Compositing and finishing](#compositing-and-finishing) | Blend a replacement, patch a frame, or match color, optics, motion blur, and grain. |
| [Output](#output) | Work at a smaller resolution, preview masks, and export video. |

Nodes that measure footage show a report after each run. Check it for camera drift, crop scale, clean-plate coverage, grain by tone, and warnings. **Track Camera**, **Match Film Look**, **Match Film Optics**, **Match Motion Blur**, **Film Grain Match**, and **Film Grain** also expose a `report` string output.

### Camera (`FilmComp/Camera`)

- **Track Camera** tracks background features outside an exclude mask and solves each frame's transform against a single reference frame, so tracking error doesn't build up over the shot. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Stabilize** warps frames and an optional mask onto the reference frame to lock the camera down, adding canvas margins by default so no frame edges get clipped. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Restore Camera Move** applies the inverse track to put the original camera motion back. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Composite to Source Resolution** puts a finished proxy replacement back on the original full-size plate. Connect the proxy after Restore Camera Move, its camera track and the stabilized cleanup coverage. Include any ground edits in that mask. The plate and proxy must share framing and timing. To recover detail, also connect the decoded crop before Paste Crop, its tracking box and the stabilized blend mask after holdouts. Use this with a crop pasted at its original tracked coordinates. A second alignment or scale adjustment will move the blend away from the crop. The node keeps the proxy's tone and restores fine detail from the crop. Pixels outside the feathered coverage stay on the source plate.

![A stabilized shot: the picture holds still while the film frame's outline moves around the padded canvas](docs/images/stabilize.webp)

<details>
<summary>View camera nodes in ComfyUI</summary>

<img src="docs/images/nodes_camera.webp" width="878" alt="Track Camera, Stabilize, Restore Camera Move, and Composite to Source Resolution in ComfyUI, with Track Camera's and Stabilize's reports from Example 01">

</details>

### Clean plates (`FilmComp/Plate`)

- **Temporal Clean Plate** rebuilds the real background behind a removed person from neighboring frames. Use `moving` for pans or tracking shots that need optical flow. On a tripod or stabilized shot, use `locked off` to enable three optional controls. **subpixel_align** corrects small background translations before averaging donor frames. **luma_match** adjusts brightness from the visible background around the repair. **edge_feather** blends outside the full removal area, including **grow**, so the performer stays covered wherever a donor is available. The **cleanup** mask shows how much came from other frames. The **valid** mask also includes untouched background. Leave these controls off to keep the previous behavior. *(Example [04](#04-remove-a-person-and-their-cast-shadow))*
- **Shadow Extract** estimates the fraction of light blocked by a cast shadow in an sRGB render. Feed it a tracked shadow mask and exclude the foreground subject. The sampling radius should reach lit ground of the same material. Increase softness if rendered texture appears in the density mask. A fully occluded neighborhood has no lighting reference and contributes no shadow.
- **Shadow Composite** applies that density to an sRGB plate in linear light. At strength 1, a density of 0.6 leaves 40% of the original light. Feed a clean background directly, or connect the old shadow's removal mask together with **Temporal Clean Plate** and its **valid** output. Grow the clean plate a few pixels beyond the repair feather. Pixels with zero validity keep their source content before relighting. Check for residual shadows during long holds and extend the temporal search if needed.
- **Clean Static Area** removes moving objects from a static background by taking each pixel's median over the frames where nothing covers it, with optional neighbor inpainting (`fill_unseen`) for pixels that are never clear. Connect the camera track on a stabilized canvas so each frame only contributes inside its valid footprint. *(Example [01](#01-remove-traffic-from-a-film-shot))*

![Clean Static Area on Example 01: SAM 3 masks the cars, then the median over unobstructed frames clears the road](docs/images/clean_plate.webp)

<details>
<summary>View clean plate and shadow nodes in ComfyUI</summary>

<img src="docs/images/nodes_plate.webp" width="718" alt="Temporal Clean Plate, Shadow Extract, Shadow Composite, and Clean Static Area in ComfyUI, with Clean Static Area's report from Example 01">

</details>

### Cropping (`FilmComp/Crop`)

- **Person Crop** follows a tracked person with a smoothed box and scales the crop to a canvas and frame grid for your video model. *(Example [05](#05-replace-a-person))*
- **Crop a Fixed Box** crops a fixed rectangle and optional region mask the same way, padding the frame count to the model's grid. *(Example [06](#06-change-a-sign-in-a-moving-shot))*
- **Crop With Box** reuses a box from another crop node to cut matching crops from reference stills or auxiliary clips, padding clips the way that node did. *(Example [05](#05-replace-a-person))*
- **Inpaint Crop** crops around a subject and removal mask at a video inpainting model's native resolution (such as VOID at 672x384) so the fill stays sharp. It boxes one object; turn off `single_object` to box every piece of the mask.
- **Paste Crop** scales a processed crop back into its box, drops padding frames, and maps an optional crop-space mask back into frame space for blending. *(Examples [05](#05-replace-a-person), [06](#06-change-a-sign-in-a-moving-shot))*

Person Crop, Crop a Fixed Box and Inpaint Crop pad the frame count to the rule picked in `frame_grid`: MiniMax H3 (17k+5, the default for the first two), VOID (8k-3, Inpaint Crop's default), Wan / Hunyuan (4k+1), LTX (8k+1), or none.

Person Crop and Inpaint Crop size the canvas from `short_edge`. Its sides are multiples of 32, and its area is at most 1.75 times the short edge squared, so a box wider than 1.75:1, 16:9 included, can get a shorter short edge. A 16:9 box gets 1344x768 at 768 (MiniMax H3's size), 832x480 at 480 (Wan's 480p size) and 672x384 at 384 (VOID's). The 32 px sides also fit models on a 16 px grid, such as Wan, or a 32 px grid, such as LTX.

<details>
<summary>View crop nodes in ComfyUI</summary>

<img src="docs/images/nodes_crop.webp" width="755" alt="Person Crop, Crop a Fixed Box, Crop With Box, Inpaint Crop, and Paste Crop in ComfyUI">

</details>

### Mattes (`FilmComp/Matte`)

- **Pick Tracked Person** extracts a single subject from a multi-person SAM 3 video track by selecting the object with the highest overlap against a reference mask. *(Examples [05](#05-replace-a-person), [08](#08-composite-a-replacement-render))*
- **Detail Strength Mask** generates a per-pixel strength map for face/detail refinement (such as full strength on the head with a gentler mouth weight, or only a band across the eyes and glasses), with optional `temporal_smooth` to clean up isolated SAM 3 dropouts. *(Example [05](#05-replace-a-person))*
- **Mask Present** checks whether a mask covers an area large enough to refine across at least `min_frames` frames, so a core **If/Else Switch** can skip a person or head pass cleanly when nobody is in the shot.

<details>
<summary>View matte nodes in ComfyUI</summary>

<img src="docs/images/nodes_matte.webp" width="710" alt="Pick Tracked Person, Detail Strength Mask, and Mask Present in ComfyUI">

</details>

### Compositing and finishing

#### Blend and repair

- **Replacement Composite** (`FilmComp/Composite`) matches a render's color, tone, sharpness, and black level to the plate. It fits the matte to the new subject's edges and fills gaps from neighboring frames. Choose `per frame`, `whole shot`, or `full frame`. Leave `grain` at `0` if **Film Grain Match** follows. Otherwise, `1.0` adds the measured grain. See [05](#05-replace-a-person) and [08](#08-composite-a-replacement-render).
- **Detail Composite** (`FilmComp/Composite`) transfers fine luminance detail while preserving the base image's color, broad shading, and silhouette. Preview `weight` through **Mask to Image**. Black preserves the base. Brighter areas show how much the refinement contributes, even when both images have identical texture. See [09](#09-advanced-character-replacement-with-minimax-h3).
- **Frame Patch** (`FilmComp/Plate`) copies a small region from an aligned donor frame to one target frame. Enter zero-based frame numbers and a convex polygon of pixel pairs in perimeter order. Feathering extends to both sides of the boundary. Check for moving objects and parallax, especially after changing framing or timing. The node skips out-of-range frames.

<details>
<summary>Protect specific frames and control face detail</summary>

Both **Replacement Composite** and **Detail Composite** accept `holdout_frames`. Enter inclusive, zero-based ranges such as `47-55, 96-105` to preserve the original input, or leave the field empty for a continuous blend. `holdout_fade` adds transition frames outside each range. **Replacement Composite** sets the matte to zero during a holdout. For a face pass, use the body composite as the original so turns retain the actor's hat and hair.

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

#### Match tone, optics, and motion

- **Match Film Look** (`FilmComp/Grade`) maps black levels and highlights to a reference shot with a smooth roll-off. Leave `soften` at `0` if **Match Film Optics** follows. Otherwise, `-1` automatically matches the film's ratio of fine to coarse detail. See [02](#02-continue-a-film-shot-with-minimax-h3) and [03](#03-finish-a-generated-shot).
- **Match Film Optics** (`FilmComp/Grade`) matches radial chromatic aberration, edge and color softness, bloom, and halation. Run it after **Match Film Look** and before grain. See the [optics recipe](#match-film-optics).
- **Match Motion Blur** (`FilmComp/Motion`) follows optical flow to blur fast movement like a film shutter while keeping still areas sharp. See [motion blur and grain tips](#motion-blur-and-grain).

<details>
<summary>Match color or use a monochrome print tint</summary>

**Match Film Look** applies `color_strength` after the tone curve. The default `0` leaves color alone. Raise it toward `1` to match the reference's color cast across eight brightness bands, and its saturation in each of six hues, from reds to magentas. A hue only one of the clips shows takes the overall saturation change at its center, blending toward the hues on either side. The report's `Color:` line shows the correction.

On the Paris shot, the render's highlights were about 25 code values warmer than the film's on an 8-bit scale, and the colors spread 1.8 times as far. At `1`, mean chroma (CbCr) fell from 12.9 to 7.8, close to the film's 7.1. Every band's cast moved toward the film's. The woman's teal dress, about as saturated in the render as in the film, keeps its color: 15.0 against the film's 15.6, where one saturation change for every hue left 11.3.

The node limits cast changes to about 15 codes per band and saturation scaling to 0.5–1.25×. It blends between shared tones and fades the correction outside the range both clips contain. Clipped whites stay neutral and luma stays fixed.

For black-and-white scans, `monochrome_print` applies a single tint sampled from the reference midtones while preserving graded luminance. It ignores `color_strength`.

</details>

#### Choose a grain node

| If you have… | Use | How it works |
| --- | --- | --- |
| A film reference | **Film Grain Match** | Measures three grain sizes and RGB correlation, then adds moving grain to a region or the whole shot. `auto_detect` fills in the gains and reports results by tone. See [03](#03-finish-a-generated-shot). |
| A render alone | **Film Grain** | Choose a `stock` and `gauge`. The GPU generates fresh grain for each frame, strongest in the midtones, without raising blacks or dulling whites. See [07](#07-add-film-grain-to-a-generated-shot). |

Both nodes live under `FilmComp/Grain` and report grain in the same units. On the H3 render, the `16 mm color, 1950s (measured)` preset produced 97–124% of the original film's moving grain across darks, midtones, and highlights without a connected reference.

**Film Grain Match** matches moving grain by default. Set `match` to `grain per frame` to count frozen texture too. That mode measures each frame on its own, so it needs about 160 pixels on the short side, and more when the film is resized down to the render's size (about 250 for 4 times). Below that the report warns that the picture's shading can look like grain.

<details>
<summary>View compositing and finishing nodes in ComfyUI</summary>

<img src="docs/images/nodes_finish.webp" width="848" alt="Replacement Composite, Frame Patch, Detail Composite, Match Film Look, Match Film Optics, Match Motion Blur, Film Grain Match, and Film Grain in ComfyUI, with the reports from Examples 03 and 07">

</details>

### Output

The three nodes in `FilmComp/Write` handle different stages of a shot.

- **Working Resolution** decodes a file from **Load Video** at the chosen short edge. It passes audio, frame rate, and a source reference to **Write Video**. To write the master at the source's size, connect `source` and `coverage`, the mask of everything the workflow changed, to **Write Video**. It keeps the original film outside that mask and reads it one frame at a time, so 4K doesn't fill your memory. If the mask is on a stabilized canvas, connect the camera `track` too. Include the ground mask and its switch if you replaced the ground. See [Example 04](#04-remove-a-person-and-their-cast-shadow) for the wiring without a track, and [Example 06](#06-change-a-sign-in-a-moving-shot) with one.
- **Preview Video** plays a temporary H.264 copy inside the node. Connect a mask to see it overlaid in yellow.
- **Write Video** uses the PyAV and FFmpeg libraries included with ComfyUI. It preserves rates such as `24000/1001`, applies BT.709 conversion and tags, and can save a review copy alongside the master. The JSON sidecar includes the workflow prompt and seeds unless ComfyUI runs with `--disable-metadata`.

| Delivery | Format | Bit depth | Container |
| --- | --- | --- | --- |
| Editing master | ProRes 422 HQ | 10-bit | MOV |
| Browser review | H.264 | 8-bit | MP4 |
| Lossless archive | FFV1 | 10-bit | MKV |
| Element with matte | ProRes 4444 | 10-bit with alpha | MOV |

For **ProRes 4444**, connect the matte from **Restore Camera Move** or another mask source. The writer records straight, full-range alpha in the file and describes it in the sidecar. The color at the element's soft edge is the finished composite, so it carries the plate behind the element. At source resolution, alpha is zero beyond the feathered coverage, where the image comes from the original plate, so keep the matte inside the coverage; Write Video warns when it isn't. See [Video I/O](#video-io) for conversion details.

<details>
<summary>View output nodes in ComfyUI</summary>

<img src="docs/images/nodes_output.webp" width="782" alt="Working Resolution, Write Video, and Preview Video in ComfyUI">

</details>

## Tips

### Camera and clean plates

- If a generated sign slides against the background, use **Track Camera** twice. Track the original sign or its mounting surface on the plate and the rigid body of the replacement on the render. Exclude moving parts. Set the same explicit **reference_frame** on both nodes where the insert lines up.
- On **Restore Camera Move**, connect the plate track to **track**, the render track to **render_track** and the moving render to **frames**. The node removes the generated drift and applies the plate motion in one warp. An optional **mask** moves with the render. Composite the corrected region onto the original plate. Leave **render_track** disconnected for an already stabilized insert.
- Keep **Stabilize** margins turned on. Without them, areas outside the reference frame get clipped and come back as stretched edge streaks after **Restore Camera Move**.
- In **Clean Static Area**, if moving objects always cover part of the region, lower `min_frames` and turn on `fill_unseen`. Leave `percentile` at `50`, because lower values pull in dark colors from whatever passed in front.
- In **Temporal Clean Plate**, `exclude_mask` keeps bystanders out of the background fill, but if someone stands directly where the removed person crosses, those pixels can't be filled. Leave it empty when bystanders are far enough back to blend into the background.

### Mattes and person replacement

- Real film weaves slightly in the gate, so a fixed `whole shot` matte in **Replacement Composite** can show a faint boundary. Switch to `full frame` if that edge becomes visible.
- When someone resembling the person you're replacing walks behind them, track the original subject with SAM 3's `max_objects` set to `1`. Otherwise the passer-by gets swapped wherever the two silhouettes touch.

### Motion blur and grain

**Motion blur**

- Run **Match Motion Blur** before grain. Start with `shutter` at `0.5`, equivalent to a 180° shutter. Lower it if fast movement smears more than in the film.
- In a test shot, `0.5` blurred a fast hand while preserving 99% of the nearby face's fine detail. At `0.2`, the hand stayed nearly as crisp as the render. Older workflows may still use `0.2` from before the [motion blur fix](https://github.com/bardisty/comfyui-filmcomp/pull/62).

**Measure the surrounding grain**

- **Film Grain Match**'s `auto_detect` writes its measured values into the node and turns itself off. Start from those numbers, then tune by eye on the encoded video.
- **Film Grain Match** measures grain by brightness in a ring around the region. If your region is much darker or brighter than its immediate surroundings (such as a dark sign against a bright sky), widen `measure_ring` until the report has enough matching tones to compare.

**Choose and tune a film stock**

- **Film Grain** works in film units, so the same stock and gauge look the same at 1080p and 4K, and a smaller gauge gives bigger, stronger grain (8 mm is very grainy, 65 mm barely). `size` and `strength` adjust from there.
- Only the `16 mm color, 1950s (measured)` stock is measured. The other stocks are starting points based on how those films behave, so tune them by eye. Black-and-white stocks add colorless grain but don't desaturate the picture.
- The measured stock was fitted to 1024 px scans, so its finest detail is extrapolated. If its grain looks too soft on a 4K master, lower `size`.

**Check the encoded master**

- Judge grain on the master. **Preview Video** keeps only about a quarter of the finest grain.
- Check the **Film Grain** report for detail finer than 0.8 px. ProRes 422 HQ and **Write Video**'s H.264 retain that detail. At `crf 18` much of it disappears, and default NVENC settings lose nearly all of it. Little color grain survives delivery encodes.

## Video I/O

When cutting a generated shot back into film, small changes to untouched pixels can make the cut visible.

| Feature | ComfyUI Save Video | FilmComp Write Video |
| --- | --- | --- |
| RGB input to YUV conversion | Truncated to 8-bit | 16-bit with accurate rounding |
| Chroma sampling | 4:2:0 | 4:2:2 for ProRes 422 HQ, 4:2:0 for H.264, 4:4:4 for FFV1 and ProRes 4444 |
| Color handling | sRGB tag | Explicit BT.709 conversion and tags |
| 23.976 fps footage | Rounded to `2997/125` | Preserved as `24000/1001` |
| Typical use | Quick previews | Masters, review copies, archives and elements with alpha |

**Write Video** handles color conversion and tagging automatically. Its H.264 review preset uses `libx264` at CRF 10 with grain tuning. In testing, this preserved 89% of the finest film grain compared with 67% without tuning, at the cost of about 40% more bitrate.

## License

FilmComp is licensed under [GPL-3.0-or-later](LICENSE), the same license as ComfyUI. The [source footage and sample photo](#source-footage) are in the public domain.

[Contributing](CONTRIBUTING.md) &emsp; [Report a bug](https://github.com/bardisty/comfyui-filmcomp/issues) &emsp; [Changelog](CHANGELOG.md)

<p align="center">
  <a href="#top"><img src="docs/images/icon.png" width="48" alt="FilmComp"><br>Back to top</a>
</p>
