<h1 id="top" align="center">
  <img src="docs/images/masthead.webp" width="880" alt="FilmComp — Compositing and finishing for ComfyUI. A wipe reveals the empty road beneath the outline of a red Mustang.">
</h1>

<p align="center">
  <a href="#installation">Install</a> &emsp;
  <a href="#quick-start">Quick start</a> &emsp;
  <a href="#using-your-own-footage">Your footage</a> &emsp;
  <a href="#examples">Examples</a> &emsp;
  <a href="#recipes">Recipes</a> &emsp;
  <a href="#nodes">Nodes</a> &emsp;
  <a href="#tips">Tips</a> &emsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

**FilmComp** brings compositing and finishing to ComfyUI. Remove passing cars, replace a performer while keeping the original background, or match a generated shot to the color, lens softness, motion blur, and grain of your footage.

Use individual nodes with digital footage, film scans, or renders from any video model. [Match a reference](#quick-start) or [try a grain preset](#07-add-film-grain-to-a-generated-shot) with the included clips, **no model downloads or API keys required**. Export a 10-bit master and a review copy in one pass.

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

In [Example 11](#11-finish-a-shot-in-one-node), **Finish Shot** gives a generated shot of a red convertible the look of the 1959 film it continues. Both clips come with FilmComp. No models or API keys are needed.

1. Open **11 Finish a shot in one node** under **filmcomp** in the template browser (**comfyui-filmcomp** for Git installs). Or drag the [downloaded workflow JSON](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/11_finish_a_shot_in_one_node.json) onto the canvas. Opening it copies both clips to `ComfyUI/input/`.
2. Press **Run**. H3 starts on the film’s soft final frame, then sharpens the car. **Compare Video** opens on **frame 50**, side by side at **100%**, so you can see the crisp grille in **A** and the softer edges and grain in **B**.
3. Open `ComfyUI/output/filmcomp_examples/`. The **ProRes 422 HQ master** and **H.264 review copy** contain the full finished render (90 frames at 24 fps). Check grain on the master at full size.

<img src="docs/images/finish_shot.png" width="880" alt="Finish Shot and its report next to Compare Video at frame 50. The raw H3 render is on the left of the comparison and the finished shot is on the right.">

| What you have | Where to start |
| --- | --- |
| A render alone | [15 Compare grain presets](#15-compare-grain-presets) or [07 Add grain and motion blur](#07-add-film-grain-to-a-generated-shot) |
| A render and a shot whose look you want | [11 Finish in one node](#11-finish-a-shot-in-one-node) or [03 Tune each pass separately](#03-finish-a-generated-shot) |
| A video too long to hold in RAM | [13 Finish a video in chunks](#13-finish-a-video-in-chunks) |
| A shot that looks too sharp, soft, or grainy | [12 Check a shot before and after finishing](#12-check-a-shot-before-and-after-finishing) |
| Several shots that should share a look | [10 Save a reference as a film profile](#10-reuse-a-film-profile) and apply it to each shot |
| A replacement render and masks, or just the bundled samples | [08b Composite with saved masks](#08b-composite-with-saved-masks) |
| A new figure that needs its shadow on real ground | [16 Transfer a cast shadow](#16-transfer-a-cast-shadow) |
| A mask or a repair to check before export | [14 Inspect a repair](#14-inspect-a-repair) |
| Original footage and a replacement render that needs masks | [08 Track the people and composite the replacement](#08-composite-a-replacement-render) |

### Compare Video

Add **FilmComp: Compare Video** to play two versions of a shot in sync. Connect the original frames to **A** and the edited frames to **B**, then press **Run**.

| Vertical wipe ([Example 08](#08-composite-a-replacement-render)) | Difference ([Example 03](#03-finish-a-generated-shot)) |
| --- | --- |
| [![Compare Video with a yellow divider between the original Paris carriage footage and the replacement render.](docs/images/compare_video.png)](docs/images/compare_video.png) | [![Compare Video at 100% zoom and 4× difference gain. Bright outlines trace the grille and windshield of the convertible.](docs/images/compare_difference.png)](docs/images/compare_difference.png) |
| Drag the yellow line across the street to see how the render changed the background color. | At **4×** gain, bright edges reveal changes to the grille. Look for fine speckles on the hood where the grain was added. |

Click either screenshot to see it at full size. [See the controls and keyboard shortcuts.](docs/nodes.md#compare-video)

## Using your own footage

Start with a few seconds of one continuous take at a constant frame rate. Use the blue loaders to select your clips. Connect **Load Video** directly to **Working Resolution** and [choose a frame range](#load-a-frame-range) to try a short section without cutting a separate file.

| Operation | Do the two clips need to line up? |
| --- | --- |
| **Check Shot**, **Finish Shot**, **Finish Video**, **Match Film Look**, **Match Film Optics**, or **Film Grain Match** on a whole shot | No. Choose a reference with similar lighting and subject matter. Its length and resolution can differ. Examples 03, 11, 12, and 13 use 92 reference frames for a 90-frame render. |
| **Replacement Composite** | Yes. Match the framing, first frame, and timing. The node resizes the render to the original and stops at the shorter clip. |
| **Inspect Repair** | Yes. Use the same size, timing, and camera position for both images and every mask. Check a stabilized edit before restoring camera motion. |
| **Film Grain Match** with `region` connected | Yes. Use the same size and timing. Outside the region the node takes pixels from `film`, so connect the repaired background there to keep earlier edits. |
| **Detail Composite** | Yes. Paste a refined crop back into the shot before transferring detail. |

**When you change shots**, leave **Match Film Optics** and **Film Grain Match** on **Automatic**. To get a starting point for tuning by eye, choose **Measure once**. [See how measurement modes work.](#measurement-modes)

**Already have masks?** Connect aligned ComfyUI `MASK` outputs directly to **Replacement Composite**. The [mask guide](#which-mask-goes-where) shows how to protect bystanders and keep the whole repair at export.

<details>
<summary>Resolution, memory, color, and sound</summary>

- **Memory.** Check **Estimated image RAM** on each **Working Resolution** node before pressing **Run**. [Select fewer frames](#load-a-frame-range) or lower the resolution to reduce the estimate. To finish the entire shot in smaller batches, use [Finish Video](#13-finish-a-video-in-chunks). Leave room for other nodes and cached images. Examples 03 and 07 load the entire render through **Get Video Components**. In 03, **Working Resolution** affects only the reference.
- **4K delivery.** In 01, 04, 04b, 05, 06, 08, 08b, and 09, [Write Video](#output) can reread the original at export. On a 4K source, the untouched background keeps its 4K detail. The edited region scales up from the working size. Keep the original file available until both exports finish.
- **Color.** Use sRGB images for the optics and shadow nodes. Convert log or HDR footage to SDR before following these recipes. [Write Video](#video-io) exports BT.709. A 10-bit master can't recover detail lost in an 8-bit source.
- **Audio.** The examples that repair a film keep its sound. The ones that finish a render, such as 03, 07 and 11, keep the render's. In 02, MiniMax H3 generates the sound. **Write Video** writes every audio sample it gets and warns when the sound runs on after the picture, for example because a model returned fewer frames than the film has.

</details>

<details>
<summary>Use individual nodes in an existing workflow</summary>

Connect the `IMAGE` batch from **VAE Decode** to **Finish Shot** → **Write Video**. Supply the render's frame rate to `fps`. Connect a film clip to `reference`, use a saved `profile`, or leave both empty for motion blur and stock grain.

For a still, try **Film Grain** or set **Film Grain Match** to `grain per frame`. Moving grain needs at least two frames in both clips. **Match Motion Blur** passes through batches shorter than three frames.

</details>

## Examples

Open a template or drag a JSON file from FilmComp's [example_workflows](example_workflows/) folder onto the canvas. Read the **Start here** note on the left. Opening an example copies its [public-domain footage](#source-footage) to `ComfyUI/input/`. Existing files keep their contents. MiniMax H3 Pro supplies the clip for 09.

In 05 and 06, a name such as `FILM_FRAMES` beside an input or output is a link to another group. Hover over it to see the wire. ComfyUI 0.48 and later show one name for all the links of an output. Older versions repeat it for each link.

| Workflow | What you need beyond FilmComp | Model files | Processing |
| --- | --- | ---: | --- |
| [11 Finish a shot in one node](#11-finish-a-shot-in-one-node) | **Nothing extra** | None | Local |
| [12 Check a shot before and after finishing](#12-check-a-shot-before-and-after-finishing) | **Nothing extra** | None | Local |
| [13 Finish a video in chunks](#13-finish-a-video-in-chunks) | **Nothing extra** | None | Local |
| [14 Inspect a repair](#14-inspect-a-repair) | **Nothing extra** | None | Local |
| [15 Compare grain presets](#15-compare-grain-presets) | **Nothing extra** | None | Local |
| [16 Transfer a cast shadow](#16-transfer-a-cast-shadow) | **Nothing extra** | None | Local |
| [03 Tune the finishing passes separately](#03-finish-a-generated-shot) | **Nothing extra** | None | Local |
| [10 Reuse a film profile](#10-reuse-a-film-profile) | **Nothing extra** | None | Local |
| [07 Add grain without a reference](#07-add-film-grain-to-a-generated-shot) | **Nothing extra** | None | Local |
| [08b Composite with saved masks](#08b-composite-with-saved-masks) | **Nothing extra** | None | Local |
| [08 Composite a saved replacement](#08-composite-a-replacement-render) | SAM 3.1 | 1.7 GB | Local |
| [01 Remove traffic](#01-remove-traffic-from-a-film-shot) | SAM 3.1 | 1.7 GB | Local |
| [04 Remove a person and shadow](#04-remove-a-person-and-their-cast-shadow) | SAM 3.1, ComfyUI ProPainter Nodes | 1.9 GB | Local |
| [04b Fill gaps with VOID](#04b-fill-the-gaps-with-void) | SAM 3.1, VOID | 18.2 GB | Local |
| [06 Change a sign](#06-change-a-sign-in-a-moving-shot) | H3, SAM 3.1 | 66.0 GB | Local |
| [02 Generate a continuation](#02-continue-a-film-shot-with-minimax-h3) | H3 | 42.0 GB | Claude by default |
| [05 Generate a replacement](#05-replace-a-person) | H3, SAM 3.1, Photo Finish | 90.7 GB | Claude by default |
| [09 Replace a character and refine the face](#09-advanced-character-replacement-with-minimax-h3) | H3, SAM 3.1, KJNodes | 90.7 GB | Local |

> [!IMPORTANT]
> **By default, 02 and 05 send images to Anthropic and can incur API charges.** To keep footage local, switch every prompt writer to Qwen3-VL 8B **before pressing Run**. Each example explains how. The other examples process footage on your ComfyUI machine.

**H3** means the MiniMax H3 models and the [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) node pack (0.9.0 or later, or 0.12.0 or later for 09). The built-in **SAM 3** nodes use the **SAM 3.1** checkpoint. Install any extra packs first, then accept ComfyUI's model prompts or [download the files manually](#models).

The **Model files** column gives the total size of each workflow's weights, rounded to the nearest 0.1 GB. You can reuse weights across examples. The totals include ProPainter's 199 MB first-run download in 04 and face refinement in 05 and 09. Add 10.6 GB for local prompts or 11.2 GB for VOID refinement.

Choosing between 04 and 04b? [Compare ProPainter and VOID on the same 60 frames at White Sands](#white-sands-benchmark).

<details>
<summary>Runtime and peak memory on an RTX 5080</summary>

| Example | Frames | Time | Peak GPU memory | Peak process RAM |
| --- | ---: | ---: | ---: | ---: |
| 03 Match a reference | 90 | 36 s | 4.4 GiB | 7.2 GiB |
| 07 Add grain | 90 | 25 s | 5.0 GiB | 4.8 GiB |
| 08 Composite a replacement | 124 | 112 s | 8.3 GiB | 13.0 GiB |
| 01 Remove traffic | 144 | 135 s | 10.2 GiB | 13.0 GiB |
| 04 ProPainter | 60 | 48 s | 8.8 GiB | — |
| 04b VOID, first pass | 60 | 146 s | 15.1 GiB | — |

These peaks include other programs on the GPU. They describe one setup and can't establish minimum VRAM requirements. Clip length, resolution, and cache settings also affect memory use. A dash means no measurement was recorded.

Examples 01, 03, 07, and 08 ran separately in ComfyUI 0.49.3 on Windows with an RTX 5080 (16 GiB). Each run started with an empty node cache and included the bundled 1024×768 clips, previews, master, and review copy. Timing excludes startup. RAM is the process's peak working set. The benchmark sampled total GPU memory every 0.6 seconds. About 3 GiB was already in use at the start. See [how the benchmark works](#how-the-benchmark-works) for 04 and 04b.

Earlier runs of 02, 05 (with face refinement), and 06 took 130 s, 436 s, and 330 s respectively. Time for 09 varies with the face pass.

</details>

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

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/01_remove_traffic_from_a_film_shot.json) &emsp; [traffic.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/traffic.mp4)

![The 1959 shot with passing cars, next to the result with the traffic removed](docs/images/example_traffic.webp)

The built-in **SAM 3** tracker uses the [SAM 3.1 checkpoint](#models) to follow the cars as the camera drifts up to **77 px**. **Track Camera** and **Stabilize** hold the background still. **Clean Static Area** recovered 95% of the area from frames where it was clear and filled the remaining 5% from nearby pixels. **Restore Camera Move** puts the drift back, and **Film Grain Match** adds moving grain inside the repair.

<details>
<summary>See how the cleanup nodes connect in ComfyUI</summary>

This view shows the path from the car masks to **Film Grain Match**. The full workflow also includes the video loader, SAM 3.1 checkpoint and prompt, cleanup region, previews, and **Write Video**.

<img src="docs/images/example_workflow.webp" width="880" alt="SAM 3 car masks feed camera tracking, stabilization, cleanup, and motion restoration. The masks grow by 24 pixels before grain matching.">

</details>

### 02 Continue a film shot with MiniMax H3

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/02_continue_a_film_shot_with_h3.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4)

![The raw H3 continuation on the left and the FilmComp finish on the right, opening at frame 50 and looping back through the cut from the 1959 film.](docs/images/example_continue.webp)

MiniMax H3 generates the next few seconds from the last frame of the 1959 convertible shot. The comparison opens on frame 50, where the raw grille looks sharp. Watch the loop return to the film to see how **Match Film Look**, **Match Motion Blur**, and **Film Grain Match** smooth the cut into the continuation.

For your own clip, describe what happens next in a sentence or two. MiniMax H3 Pro's **Context-IR Prompt** looks at the clip's last frame and writes the full H3 prompt from your idea, and **Canvas & Timing** sets the render's size from the clip's shape. The writer can't see the rest of the clip, so say which way people, cars, and the camera are moving.

**Requires** the [MiniMax H3 models](#models) and [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later. Choose the prompt writer before running.

- **Claude (default)** sends your idea and the last frame to Anthropic. Put the API key in `ComfyUI/user/anthropic_api_key.txt`. The sample prompt cost a few cents.
- **Local** uses [Qwen3-VL 8B](#models). Set `provider` to the local LLM and enable **Local prompt LLM** with `Ctrl+B`.

### 03 Finish a generated shot

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/03_finish_a_generated_shot.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Open **03 Finish a generated shot** and press **Run** to adjust the finishing passes individually on the saved continuation from [Example 02](#02-continue-a-film-shot-with-minimax-h3). Read across each row. The first five panels show the same crop of frame 52 as the passes accumulate. The last shows the reference film.

![The grille darks change slightly after tone matching, the headlight edges soften after optics, the road blurs with motion, and grain returns to the pavement.](docs/images/recipe_insert.webp)

**Match Film Look** raised the black point from 0.023 to 0.032. **Match Film Optics** added 1.6 px of softness and skipped effects it couldn't measure reliably, including halation. Watch the lane markings during playback to judge **Match Motion Blur**. Check the road surface at full size after **Film Grain Match**.

To try the wipe yourself, add [**Compare Video**](#compare-video). Connect `images` from the generated shot’s **Get Video Components** to **A**, `composite` from **Film Grain Match** to **B**, and `fps` from the same **Get Video Components** to `fps`. In the advanced controls, set `start_frame` to `50` and `frame_count` to `6` to match the difference screenshot above. Run, drag the yellow line across the grille, then switch to **100%** to inspect the pavement.

<details>
<summary>How closely did the continuation match the film?</summary>

In Example 03, **Film Grain Match** measured the finished darks at 109% of the reference, midtones at 92%, and highlights at 95%. In the earlier [Example 02](#02-continue-a-film-shot-with-minimax-h3) comparison below, the dashed line marks the original film in each tonal range.

![Moving grain as a percentage of the original. Darks went from 31% to 109%, midtones from 20% to 92%, and highlights from 22% to 96%.](docs/images/grain_by_tone.jpg)

Example 02 used **Match Film Look** for softness. Its 1.9 px blur brought the ratio of fine to coarse detail from 0.70 to the film's 0.50. Example 03 leaves `soften` at `0` and gives that job to **Match Film Optics**.

</details>

### 04 Remove a person and their cast shadow

[**ProPainter workflow**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/04_remove_a_person_and_their_cast_shadow.json) &emsp; [**VOID workflow**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/04b_remove_a_person_and_their_cast_shadow_with_void.json) &emsp; [white_sands_walker.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/white_sands_walker.mp4)

![A walker at White Sands, the person and shadow masks, the gaps in the clean plate, and the finished shot of the empty landscape.](docs/images/example_shadow.webp)

**ProPainter** was faster and used less GPU memory on this shot. [Example 04b](#04b-fill-the-gaps-with-void) uses ComfyUI's built-in **VOID** nodes, so FilmComp is the only custom node pack you need. [Compare speed and image quality](#white-sands-benchmark).

For **ProPainter**, install [ComfyUI ProPainter Nodes by daniabib](https://github.com/daniabib/ComfyUI_ProPainter_Nodes) and restart ComfyUI. The pack downloads its weights on first use. Both workflows use [SAM 3.1](#models).

One person walks across the sand at White Sands National Park. In group 02, two **SAM 3** tracks look for `person` and `shadow`, each with `max_objects` set to 1. Watch the yellow overlay from the walker's boots to the far end of the shadow. Combining the masks keeps the shadow out of the sand that **Temporal Clean Plate** borrows from other frames.

The bundled clip is already stabilized. With `camera` set to `locked off`, **Temporal Clean Plate** searches all 60 frames without tracking camera motion. On this clip, it recovered 74% of the removal area. Compare the previews in group 03. Part of the sand stays in shadow for the entire shot. The second preview marks that strip and the other gaps in yellow.

**ProPainter** sees the whole sequence. **Image Composite Masked** pastes only the yellow areas back onto the plate, so the rest keeps its detail. If the shot has no gaps, **Mask Present** and **If/Else Switch** skip ProPainter.

**Watch the notch in the ridge and the shrubs below it.** On the left, ProPainter fills the entire removal area. On the right, FilmComp recovers the ridge from nearby frames, keeping its outline steadier and the shrubs sharper. Both runs start with the same person and shadow masks and use the same ProPainter settings at 640×360.

![Close-up of the same frames at White Sands. The ridge softens with ProPainter alone on the left and stays more defined with FilmComp and ProPainter on the right.](docs/images/example_shadow_ridge.webp)

**For your own shot**, adjust `grow` to cover the fringe around a good mask. This example adds 42 pixels to catch the walker's windblown hair. If the whole shadow is missing, try a more specific prompt or connect a tracked or hand-drawn shadow mask to **source** on **Remove both together**. Raising the object limit on the person track can pick up a second person.

For a pan or tracking shot, set `camera` to `moving` and adjust `search_frames`. The gap mask also catches partial repairs where more than 1% of the original remains inside the removal area.

#### 04b Fill the gaps with VOID

Open the [**VOID workflow**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/04b_remove_a_person_and_their_cast_shadow_with_void.json), accept the [model downloads](#models) and press **Run**. ComfyUI may prompt for both VOID checkpoints even when refinement is off.

The clip, SAM tracks and clean plate are the same as in 04. VOID sees the whole plate. Group 07 keeps its output only in the gaps marked yellow in group 03 and a narrow feathered border. It skips VOID if the plate is complete and saves the master and review copy in `output/filmcomp_examples/`.

Start with **one pass**. If the fill flickers, turn on **Run the refinement pass** in group 06. It uses RAFT optical flow from the first pass to guide a second render.

For your own clip, match **VOID working size** in group 04 to the shot's aspect ratio and describe the empty scene in group 05. The workflow repeats the last frame and mask to reach a length VOID supports, then trims the output. The 60-frame sample goes through VOID as 61 frames and comes back as 60.

#### White Sands benchmark

Both workflows removed the walker and shadow. On this 60-frame shot, **FilmComp + ProPainter took about a third of the time** and preserved the ridge about as well as FilmComp + VOID.

| Workflow | Time | Peak GPU memory |
| --- | ---: | ---: |
| [04 FilmComp + ProPainter](#04-remove-a-person-and-their-cast-shadow) | 48 s | 8.8 GiB |
| [04b FilmComp + VOID, first pass](#04b-fill-the-gaps-with-void) | 146 s | 15.1 GiB |

**Watch the notch in the ridge and the shrubs below it.** Compare each column from top to bottom. The top row fills the entire mask. In the bottom row, **Temporal Clean Plate** recovers 74% of the masked area from nearby frames, leaving only the gaps to fill. All four repairs use the same person and shadow masks, grown by 42 pixels.

![Four animated crops of the White Sands repair. ProPainter is on the left and VOID on the right. The ridge and shrubs stay more defined with FilmComp in the bottom row.](docs/images/example_shadow_four_way.webp)

**Ridge error** measures how closely the repair matches the ridge when the walker moves out of the way. Lower is better. On this shot, recovering the background first reduced ridge error by 79% for ProPainter and 70% for VOID.

| Ridge error | ProPainter | VOID, first pass |
| --- | ---: | ---: |
| Fill the entire mask (top row) | 2.21 | 1.79 |
| Recover the background first (bottom row) | **0.47** | **0.54** |

##### How the benchmark works

**Image quality.** For each ridge pixel covered by the grown mask, the benchmark compares its repaired brightness with its average brightness in frames where it was visible. Every run uses the same locations, each visible in at least four frames. The score is the mean absolute difference in 8-bit luma levels. It excludes sand that stayed in shadow throughout the shot.

**Timing.** The table reports one run per workflow in ComfyUI 0.49.3 on an RTX 5080 with 16 GiB of VRAM. Both runs tracked the person and shadow, built the clean plate, filled gaps at 640×360 and wrote a 1600×900 ProRes master and H.264 review copy. Only the SAM checkpoint and its two text prompts were cached. Peak GPU memory includes all programs on the GPU, sampled every 0.6 seconds.

**VOID settings and refinement.** The first pass used 30 steps, CFG 6 and seed 43. A repeat with the VOID models and prompts cached took 134 s. With the first pass cached, refinement and export took 112 s. Ridge error changed from 0.54 to 0.55.

**Smaller masks.** Without a clean plate or mask growth, VOID's first pass scored 1.41 with the person and shadow masks and 1.43 with the person mask alone. VOID removed the long shadow even with just the person mask. The FilmComp workflows track the shadow separately to keep shadowed sand out of the clean plate.

A separate run with just the person mask took 120 s and peaked at 14.5 GiB. It tracked one subject and saved only a 640×360 MP4, so its time isn't directly comparable to the two master exports.

### 05 Replace a person

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/05_replace_a_person.json) &emsp; [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage.mp4) &emsp; [garage_mechanic.jpg](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/garage_mechanic.jpg) (optional photo)

![The 1950 carriage ride with the young man, next to the result with an older man in his place](docs/images/example_replace.webp)

Replace the young man on a 1950 Paris carriage ride with an older man while keeping the woman beside him and the moving street intact. To try the [same compositing recipe](#replace-a-person) with a saved render and masks, skip to [Example 08b](#08b-composite-with-saved-masks).

**Requires** [MiniMax H3 models, the Viggle Remake swap LoRA and SAM 3.1](#models), [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later, and [Photo Finish](https://github.com/bardisty/comfyui-photo-finish). Choose the prompt writers before running.

- **Claude (default)** sends the repainted frame, a contact sheet of the shot, and any reference photo to Anthropic. Put the API key in `ComfyUI/user/anthropic_api_key.txt`. The two prompts for the sample cost 15 to 25 cents.
- **Local** uses [Qwen3-VL 8B](#models). Set `provider` to the local LLM on **both** prompt writers and enable **Local prompt LLM** with `Ctrl+B`.

**How the swap works**

1. H3-Image repaints a single reference frame.
2. MiniMax H3 Pro's **Remake Prompt** looks at the repaint and the shot, and writes the Viggle Remake prompt from a sentence saying who is replaced.
3. **Remake Chunked Sampler** uses Viggle Remake's swap LoRA to carry the repaint through the shot. The frame selected in group 02 sets the keyframe pin in group 03.
4. **Replacement Composite** puts the new man back onto the footage.
5. An H3 `ref2va` pass refines his face. MiniMax H3 Pro's **Context-IR Prompt** writes its prompt from a sentence or two saying what he does. Turn off **Change: refine the face** to skip it.

<details>
<summary>Use a reference photo or inspect the face pass</summary>

In group 02, turn on **Change: use a photo of the new person**. Load a clear photo of a man or try the included 1943 Kodachrome of a garage mechanic. H3-Image matches the person to the shot's lighting, focus, and grain. The face pass uses the photo as an extra reference, and its prompt writer looks at it too.

The Paris clip fits one 124-frame window. Group 03 uses a six-step swap at 640×480. FilmComp fits the result to the 1024×768 plate for compositing. Both modes use the same `idea` in **Remake Prompt** and **Context-IR Prompt**, because it refers to the pictures instead of describing him. A longer shot is split into windows, and each one gets its own prompt. Paste a finished prompt into `idea` to use it as written.

To inspect the tracked head, moving crop, or raw face render, select the corresponding muted green preview and press `Ctrl+M`. Mute these previews again when skipping face refinement.

</details>

### 06 Change a sign in a moving shot

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/06_change_a_sign_in_a_moving_shot.json) &emsp; [freeway_sign.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/freeway_sign.mp4)

![The 1959 freeway sign reading Pasadena and Harbor Freeway, next to the result reading Hollywood and Ventura Freeway](docs/images/example_sign.webp)

Change “Pasadena / Harbor Freeway” to “Hollywood / Ventura Freeway” while keeping the sign fixed to its supports. The [moving-camera recipe](#regenerate-a-region-on-a-moving-camera) stabilizes the sign for editing. MiniMax H3 Pro's **Region Hi-Res Latent** handles the high-resolution pass.

**Requires** [MiniMax H3 models and SAM 3.1](#models) and [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.9.0 or later.

### 07 Add film grain to a generated shot

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/07_add_film_grain_to_a_generated_shot.json) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Run **Match Motion Blur**, then **Film Grain** with the `16 mm color, 1950s (measured)` stock. This uses the same render as [Example 03](#03-finish-a-generated-shot), so you can compare grain from a stock preset with grain measured from the original film. Try a smaller gauge for coarser, stronger grain.

**Compare the pavement beside the headlight.** These 2× crops use the same frame, stock, strength, and seed. Only the gauge changes.

![Grain on the same frame at 8, 16, 35, and 65 mm. It is coarsest at 8 mm and barely visible at 65 mm.](docs/images/grain_gauges.webp)

To try two stocks on the same frames before exporting, open [15 Compare grain presets](#15-compare-grain-presets).

### 08 Composite a replacement render

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/08_composite_a_replacement_render.json) &emsp; [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage.mp4) &emsp; [paris_carriage_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage_render.mp4)

![The original 1950 carriage ride, the raw Viggle-Animate render, and the new man composited onto the real film](docs/images/example_composite.webp)

This example uses a saved render from the earlier Viggle-Animate version of Example 05 in photo mode. The replacement model redrew the whole frame, making the woman and the Paris street in the middle image warmer and more saturated than the 1950 film on the left.

1. **SAM 3** tracks people in both clips using the [SAM 3.1 checkpoint](#models).
2. **Pick Tracked Person** isolates the new man.
3. **Replacement Composite** fits the matte to his outline and matches his color and sharpness to the film. The woman and street stay untouched.
4. **Match Motion Blur** and **Film Grain Match** finish only the area inside that matte.

For your own shot, load the original and a frame-for-frame render from Wan Animate, VACE, or another model. Edit the three blue prompts for the original person, who stays, and the new person. Check [the masks](#which-mask-goes-where) before finishing. This follows the [Replace a person](#replace-a-person) recipe without face refinement.

### 08b Composite with saved masks

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/08b_composite_with_saved_masks.json) &emsp; [Original film](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage.mp4) &emsp; [Replacement render](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage_render.mp4) &emsp; [Moving masks](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/paris_carriage_masks.webp)

Replace the man in the carriage while keeping the woman and the Paris street from the film. This version includes the three masks tracked in [Example 08](#08-composite-a-replacement-render). **No model downloads, extra node packs, or API keys are required.**

1. Open **08b Composite with saved masks** and press **Run**. In **Compare Video**, drag the divider across the man's face. **A** shows the original film and **B** shows the finished composite.
2. Switch to **B only** and turn on **Mask**. Step through the frames to follow the matte. Turn **Mask** off and choose **Difference** to check the background.
3. Try changing `edge` on **Replacement Composite** to **grow and feather**. Adjust `grow` and `feather`, then check the cap and shirt at **100%**. Mute **Write Video** with `Ctrl+M` to skip saving a new master on each run.

| B only with Mask | Difference at 4× |
| --- | --- |
| [![A yellow overlay follows the man's cap and shirt while leaving the woman and street clear.](docs/images/saved_masks_overlay.png)](docs/images/saved_masks_overlay.png) | [![Only the man and his outline light up in Difference view. The woman and street stay black.](docs/images/saved_masks_difference.png)](docs/images/saved_masks_difference.png) |
| Yellow shows the matte from **Replacement Composite**. | Black means the pixels match the original film. |

**Compare Video** previews the first 24 frames. **Write Video** saves all 124 frames as a ProRes master and an H.264 review copy in `ComfyUI/output/filmcomp_examples/`. For a faster test, set both **Working Resolution** nodes to `480p`.

[Example 14](#14-inspect-a-repair) uses the same shot to show how to catch a coverage mask that cuts into the replacement.

<details>
<summary>Use masks from another tool</summary>

Match the framing and timing of the original and replacement. Supply one mask per frame for each moving subject. If you already have `MASK` batches, connect them directly to **Replacement Composite**. For separate grayscale mask videos, use **Load Video** → **Get Video Components** → **Convert Image to Mask** for each video. Choose red on all three converters because the channels in a grayscale video are identical.

The sample packs all three masks into one lossless animated WebP. **Load Image** reads all 124 frames. Connect its `IMAGE` output to three **Convert Image to Mask** nodes. Each reads a different color channel. Yellow in the WebP marks the overlap of red and green.

![The mask file feeds three Convert Image to Mask nodes. Red selects the original man, green selects his replacement and blue protects the woman.](docs/images/saved_masks_channels.png)

| Sample channel | Connect to | What to select |
| --- | --- | --- |
| Red | `original_mask` | The man to cover in the film |
| Green | `generated_mask` | The new man in the render |
| Blue | `exclude_mask` | The woman to keep from the film |

Leave **Film Grain Match** on **Automatic** so it updates the gains when you change the footage, mask, or working resolution.

</details>

### 09 Advanced character replacement with MiniMax H3

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/09_advanced_character_replacement_with_minimax_h3.json) &emsp; [dancer_1949.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/dancer_1949.mp4) &emsp; [Watch the finished composite](docs/images/santa_filmcomp.mp4)

![The dancer in the 1949 film, and Santa in the same pose in the finished composite](example_workflows/09_advanced_character_replacement_with_minimax_h3.jpg)

Replace a dancer with Santa while keeping the original camera movement. This builds on [Example 05](#05-replace-a-person) and [Example 08](#08-composite-a-replacement-render). [MiniMax H3 Pro Example 12](https://github.com/bardisty/comfyui-minimax-h3-pro#12-composite-santa-back-into-the-film) covers the same workflow's swap and high-resolution settings.

**Requires** FilmComp 0.4.0 or later, [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) 0.12.0 or later, [KJNodes](https://github.com/kijai/ComfyUI-KJNodes), and the [models for Example 09](#models). Restart ComfyUI after updating. Check for the `cleanup` output on **Temporal Clean Plate** in group 08 and the `face_mask` input on **Detail Composite** in group 13.

The clip and all four prompts are included, so the example runs on your machine as supplied, without an API key.

To replace the dancer with someone else, change the sentence in group 01. Then set `provider` on both prompt writers, in groups 05 and 11, to choose who writes the new prompts.

- **`local LLM (llm input)`** keeps the images on your machine. Put [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`. Choosing this option turns on its loader.
- **`claude`** sends your sentence, the repaint, sample frames and the head crop to Anthropic. [Set up credentials](https://github.com/bardisty/comfyui-minimax-h3-pro#credentials) first. Writing the four sample prompts cost about $0.37.

For a new shot, start with the ground replacement and face exclusions off. Both are set up for this dancer. [Adapt the workflow, export at source resolution, and troubleshoot the face pass.](docs/example-09.md)

### 10 Reuse a film profile

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/10_reuse_a_film_profile.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Give several shots the look of one film scan. **Analyze Film** measures the reference once. **Apply Film Profile** checks each new shot to decide how much to adjust its tone, color, optics, and grain.

<img src="docs/images/film_profile.png" width="880" alt="Analyze Film passes the 1959 reference measurements to Apply Film Profile. The reports show the measured grain and the corrections for the generated shot.">

1. Open **10 Reuse a film profile** and press **Run**. The upper branch saves the measurements to `ComfyUI/output/filmcomp_profiles/Convertible 1959.json`. The file contains no footage.
2. **Compare Video** opens on **frame 50**, side by side at **100%**. Compare the grille bars and windshield edges, then set `grain_strength` to zero and run again to see how the hood changes.
3. For another shot, add **Load Film Profile** and select the saved JSON. Connect `profile` to **Apply Film Profile** and the new frames to `images`. The original film can stay offline.

![Frame 50 in Compare Video at 100% zoom. The raw H3 render on the left has crisp grille bars. The film profile on the right softens the edges and adds grain across the hood.](docs/images/film_profile_compare.png)

**A** is the raw H3 render. **B** has the film profile applied. H3 locked frame 0 to the last frame of the 1959 scan, so both sides start soft. By frame 50, the raw render has sharpened enough to see what the profile changes.

**Apply Film Profile** processes all 90 frames. **Compare Video** previews frames 50 through 61. To save a master, connect the processed images and the lower **Working Resolution** node’s `fps` and `audio` to **Write Video**. See [profile controls, masks, and measurement limits](docs/nodes.md#film-profiles).

### 11 Finish a shot in one node

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/11_finish_a_shot_in_one_node.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Run the [bundled example](#quick-start) to see how **Finish Shot** matches tone, color, and optics, adds motion blur to fast movement, then adds grain. Lower `strength` for a lighter finish. To see what each pass does, turn off one switch and run again. Try `optics` first and watch the grille.

For your own footage, replace the top clip with your render.

| What you have | How to connect Finish Shot |
| --- | --- |
| A reference clip or still | Keep the render on `images`. Connect the film to `reference` as in the example. |
| A saved look from [Example 10](#10-reuse-a-film-profile) | Disconnect `reference` and connect **Load Film Profile** to `profile`. |
| Just the render | Leave `reference` and `profile` empty. Choose a `stock` for grain. Motion blur still follows the render. |

**Compare Video** previews frames 50 through 61. **Write Video** exports the whole shot by default, capped at 1080p. To process and save just those 12 frames, [set the range on the render](#load-a-frame-range). To skip export while testing, select **Write Video** and press **Ctrl+M**. Press **Ctrl+M** again to enable export.

See [Finish Shot controls and masks](docs/nodes.md#finish-shot) or [use separate nodes](#03-finish-a-generated-shot) for finer control. To check the result against the film, try [Example 12](#12-check-a-shot-before-and-after-finishing).

### 12 Check a shot before and after finishing

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/12_check_a_shot_before_and_after_finishing.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

**Check Shot** suggests which settings to try and passes the frames through unchanged. Open **12 Check a shot before and after finishing** and press **Run**. The two reports compare the raw H3 render and the finished shot to the same 1959 film.

[![Check Shot reports in ComfyUI. A flags sharper edges and less moving grain than the reference. B shows the measurements after Finish Shot, with both warnings cleared.](docs/images/check_shot.png)](docs/images/check_shot.png)

1. **Read A.** The render has sharper edges and less moving grain than the film. A smaller edge softness value means a sharper edge.
2. **Check B.** With **Finish Shot** enabled, both measurements move closer to the film. Turn off `optics` and run again to bring back the sharpness warning. Restore `optics` and turn off `grain` to isolate the grain warning.
3. **Look at frame 50.** H3 starts on a soft frame and sharpens the car. **Compare Video** opens side by side at **100%**. Inspect the grille and windshield, then play the preview to judge the grain on the hood.

Both reports cover the full shot. Only the preview uses frames 50 through 61. This example writes a temporary comparison and leaves your output folder untouched.

For a quick check in any workflow, connect your frames to `images` and press **Run**. The node can flag possible cuts, crushed blacks, clipped highlights, frozen grain, and existing motion blur. Connect a film clip to `reference` or a saved look to `profile` to compare sharpness and grain. [How to read the warnings](docs/nodes.md#check-shot).

### 13 Finish a video in chunks

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/13_finish_a_video_in_chunks.json) &emsp; [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible.mp4) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Use **Finish Video** when the whole shot won't fit in RAM. Connect **Load Video** directly. The node reads a few frames at a time and writes one continuous video. It measures the look once, carries motion across each join, and keeps the grain moving.

1. Open **13 Finish a video in chunks** and press **Run**. The example processes 90 frames in groups of 8 and saves a ProRes master, an H.264 review copy, and a settings file in `output/filmcomp_examples`.
2. Play the review around two seconds. Frames 47 and 48 fall on opposite sides of a chunk boundary. Watch the grille and the grain on the hood.
3. For your own shot, replace the top clip and set `chunk_size` to `0` for automatic sizing. Leave `frame_count` at `0` to export through the end. The render supplies the audio.

<img src="docs/images/finish_video.png" width="780" alt="Two Load Video nodes feed Finish Video. The report shows 90 frames exported in 12 chunks with the finished convertible at frame 50.">

The full 1024×768 render takes 810 MiB as an image batch. Here the working window holds 8 frames plus 2 neighbors for motion blur, or 90 MiB. Measurements, temporary copies, and encoding use additional memory. [See how automatic sizing works.](docs/nodes.md#finish-video)

Use a second **Load Video** for the reference, connect a saved film profile instead, or leave both empty for motion blur and stock grain. For a mask or an image batch you can edit further, use [Finish Shot](#11-finish-a-shot-in-one-node).

### 14 Inspect a repair

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/14_inspect_a_repair.json) &emsp; [Footage and saved masks from Example 08b](#08b-composite-with-saved-masks)

The replacement looks fine in the working image, but the coverage mask would cut off part of the man's cap and shirt when you put the repair back on the source. **Inspect Repair** shows where. This example uses bundled files and writes only a temporary preview.

1. Open **14 Inspect a repair** and press **Run**. In group 03, look for the pink rim around the man. On frame 0, **10,881 pixels** fall outside coverage.
2. Click **Next flag** to step through the affected frames. Click **Focus** to zoom in, then choose **Edges** to see the yellow mask outline and turquoise coverage boundary without the tint.
3. Switch back to **Overlay**. Change `expand` on **Grow Mask** from `-8` to `24` and run again. All 24 frames now show zero pixels outside coverage. Only the coverage mask changed. The composite stayed the same.

| Too tight (`-8`) | Room for the soft edge (`24`) |
| --- | --- |
| [![Pink marks the part of the cap beyond the coverage boundary.](docs/images/inspect_coverage_tight.png)](docs/images/inspect_coverage_tight.png) | [![The turquoise coverage outline now surrounds the yellow mask with room to spare.](docs/images/inspect_coverage_fixed.png)](docs/images/inspect_coverage_fixed.png) |

<img src="docs/images/inspect_repair.png" width="600" alt="Inspect Repair in ComfyUI showing the mask, outside pixel count, Next flag button and report for all 24 frames.">

For your own shot, start with just a `mask` to check for empty masks or sudden changes in area. Connect `valid` from **Temporal Clean Plate** to see gaps in red. [See the inputs, colors and flag thresholds.](docs/nodes.md#inspect-repair)

### 15 Compare grain presets

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/15_compare_grain_presets.json) &emsp; [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/convertible_h3_render.mp4)

Try any two of the 12 **Film Grain** presets without exporting a video. The example loads frames 50 through 61 of the convertible, after the soft opening. Both nodes use the same images and seed.

1. Press **Run**. **Compare Video** opens side by side at **200%**, on the pavement beside the headlight. **A** has fine 65 mm grain. **B** has coarser Super 8 grain.
2. Play the loop. Hold **A** to see the left version on both sides, then release to see the change. Frame `0` in the viewer is frame 50 of the source.
3. Change `stock` on either **Film Grain** node and run again. Leave `gauge` at `from stock` to try the complete preset. To compare two stocks at the same film size, set both gauges to `16 mm`.

To try your own clip, set `start_frame` on **Working Resolution** to `0` if it has 50 frames or fewer.

<img src="docs/images/grain/compare.png" width="760" alt="Compare Video at 200% on source frame 50. The pavement looks smooth with 65 mm grain on the left and has visible Super 8 texture on the right.">

#### Choose a grain preset

These **400%** crops show the same patch of pavement and red fender with each preset's default gauge, strength and size. Click a crop to see it at full size. Black-and-white presets add neutral grain and keep the car red.

| **65 mm color, fine grain** | **35 mm color, pushed** | **Super 16 color, documentary** |
| --- | --- | --- |
| [![Smooth pavement next to the headlight.](docs/images/grain/65mm.png)](docs/images/grain/65mm.png) | [![Colored flecks in the shadows around the lamp.](docs/images/grain/35mm.png)](docs/images/grain/35mm.png) | [![Fine texture on the pavement and fender.](docs/images/grain/super16.png)](docs/images/grain/super16.png) |
| Subtle texture on smooth surfaces | Stronger color grain in shadows | Fine texture across a broad range of tones |

| **16 mm black-and-white, newsreel** | **Super 8 color, home movie** | **8 mm black-and-white, reversal** |
| --- | --- | --- |
| [![Coarse neutral texture on the light pavement.](docs/images/grain/newsreel.png)](docs/images/grain/newsreel.png) | [![Soft patches of color on the road and fender.](docs/images/grain/super8.png)](docs/images/grain/super8.png) | [![Broad patches of light and dark on the red fender.](docs/images/grain/reversal.png)](docs/images/grain/reversal.png) |
| Neutral grain in brighter midtones | Coarse color grain on the pavement | Large, soft grains in darker areas |

<details>
<summary>See the measured 1950s preset and five more stocks</summary>

| **16 mm color, 1950s (measured)** | **Color negative, fine grain** | **Color negative, fast** |
| --- | --- | --- |
| [![The default grain from the 1950s film scans.](docs/images/grain/measured.png)](docs/images/grain/measured.png) | [![Fine grain on the gray pavement.](docs/images/grain/fine.png)](docs/images/grain/fine.png) | [![More visible color grain in the shadows.](docs/images/grain/fast.png)](docs/images/grain/fast.png) |

| **Color reversal** | **Black-and-white, fine grain** | **Black-and-white, fast** |
| --- | --- | --- |
| [![Color grain along the dark edge of the headlight.](docs/images/grain/color-reversal.png)](docs/images/grain/color-reversal.png) | [![Light neutral texture on the pavement.](docs/images/grain/bw-fine.png)](docs/images/grain/bw-fine.png) | [![Stronger neutral grain on the road and fender.](docs/images/grain/bw-fast.png)](docs/images/grain/bw-fast.png) |

</details>

Only **16 mm color, 1950s (measured)** was fitted to the bundled film scans. The other presets are creative starting points. [See all 12 stock names and gauges](docs/nodes.md#film-grain-presets) or use your pick in [Example 07](#07-add-film-grain-to-a-generated-shot). **Finish Shot** and **Finish Video** offer the same presets when you leave `reference` and `profile` disconnected.

### 16 Transfer a cast shadow

[**Workflow JSON**](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/16_transfer_a_cast_shadow.json) &emsp; [Empty plate](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/white_sands_plate.mp4) &emsp; [Astronaut render](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/white_sands_astronaut_render.mp4) &emsp; [Masks](https://github.com/bardisty/comfyui-filmcomp/raw/main/example_workflows/media/white_sands_walk_masks.webp)

![The same astronaut walks across White Sands twice. On the left the sand stays bare. On the right a shadow bends over a mound of twigs and the boots leave footprints and dust.](docs/images/example_shadow_transfer.webp)

Put a generated figure into real footage and bring their shadow and footprints along. MiniMax H3 drew this astronaut and redrew the whole desert around them. The example takes the astronaut, the shadow and a narrow strip of trodden sand, and puts them on the empty shot from [Example 04](#04-remove-a-person-and-their-cast-shadow).

1. Open **16 Transfer a cast shadow** and press **Run**. The masks are included, so nothing needs to be downloaded.
2. In **Compare Video**, drag the divider across the shadow at **200%**. **A** is the raw render. **B** has the film's sand and twigs under the shadow. Step through the frames to see the footprints and dust.
3. Change `strength` on **Shadow Composite** and run again. At `0` the astronaut floats. H3 made the shadow too dark for this scene, and `0.82` brings it close to the walker's real shadow in the original clip.

![Two close-ups with the raw render on the left. In the first, its dark blue shadow becomes a lighter, softer one over the film's own sand and twigs. In the second, the footprint and the dust behind the boot look the same on both sides.](docs/images/example_shadow_transfer_ground.png)

**Shadow Extract** measures how much light the shadow blocks, and **Shadow Composite** darkens the film by that amount. Outdoor shadows look blue because the sky still lights them. A `tint` of `1` matches the walker's real shadow in this clip. Set it to `0` for a neutral shadow, such as indoors or under clouds.

The footprints and dust sit in a strip painted over the astronaut's path. A **Replacement Composite** takes that strip from the render and matches its color to the film. It covers about 4% of the frame. Outside it, only the astronaut and the shadow change the picture.

For your own shot, lock the camera in both clips and match their framing and length. Track the figure and the shadow as two masks, as [Example 04](#04-remove-a-person-and-their-cast-shadow) does. Paint the strip on a single frame, because it doesn't move. If the footage already has a shadow in the way, [remove it in the same node](docs/nodes.md#clean-plates-filmcompplate).

### Models

Examples [03](#03-finish-a-generated-shot), [07](#07-add-film-grain-to-a-generated-shot), [08b](#08b-composite-with-saved-masks), [10](#10-reuse-a-film-profile), [11](#11-finish-a-shot-in-one-node), [12](#12-check-a-shot-before-and-after-finishing), [13](#13-finish-a-video-in-chunks), [14](#14-inspect-a-repair), [15](#15-compare-grain-presets), and [16](#16-transfer-a-cast-shadow) run without model downloads. For the others, accept ComfyUI's download prompt or use the **Examples** column to find the files for your workflow. Folder names are relative to `ComfyUI/models/`.

<details>
<summary>Show model downloads, sizes, and destination folders</summary>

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

</details>

### Source footage

- Examples 01, 02, 03, 06, 07, 10, 11, 12, 13, and 15 use [*Freeway Driving*](https://archive.org/details/202248_Freeway_Driving) (Fass-Levy Films, 1959) from the Prelinger Archives.
- Examples 04, 04b, and 16 use a stabilized 1600×900 crop of [*White Sands Trackways Research Pt 1*](https://www.nps.gov/whsa/learn/nature/footprintsmedia.htm) at 16:19. Courtesy of the National Park Service. The plate in 16 is the finished shot from 04, scaled to 1344×768. MiniMax H3 generated the astronaut.
- Examples 05, 08, 08b, and 14 use [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window) (Kenneth Richter for Linjebuss, 1950), also from the Prelinger Archives.
- Example 05's photo mode and the render in Examples 08, 08b, and 14 use [*Garage mechanic near Newark, N.J.*](https://www.loc.gov/pictures/item/2017878857/) (Marjory Collins for the Office of War Information, 1943), from the Library of Congress FSA/OWI color photographs.
- Example 09 uses [*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet, 1949) from the Prelinger Archives.

All five sources are in the public domain.

## Recipes

| Goal | Order of operations |
| --- | --- |
| [Choose the right mask](#which-mask-goes-where) | Select the subjects → protect bystanders → check the edit and export masks |
| [Tune optics or grain](#measurement-modes) | Measure the shot → adjust the controls → check the result |
| [Match film optics](#match-film-optics) | Measure the reference → check edges and highlights → adjust the effect |
| [Replace a person](#replace-a-person) | Track both people → composite → refine the face → finish |
| [Regenerate a region](#regenerate-a-region-on-a-moving-camera) | Stabilize → clean → crop and regenerate → restore camera motion |
| [Finish a generated shot](#finish-a-generated-shot) | Match tone → match optics → add motion blur → add grain |

**Add grain last.** Any blur you apply afterward will soften the grain too. Nodes marked *(core)* come with ComfyUI.

### Which mask goes where?

Connect a mask to **Preview Video** to see its selected area in yellow. In a grayscale view, white selects the area and black leaves it out. Use a single mask for a fixed area or one per frame for a moving subject.

To check whether the export area includes the whole repair, connect the edit mask to `mask` and the export mask to `coverage` on [**Inspect Repair**](#14-inspect-a-repair). Pink marks anything that extends past the boundary.

The first row shows the three masks that [Example 08](#08-composite-a-replacement-render) tracks and [Example 08b](#08b-composite-with-saved-masks) loads from disk. The second shows how the output matte from **Replacement Composite** guides finishing and export.

![Original man, generated man, and protected woman highlighted separately. The finishing region follows the replacement. The wider coverage includes the soft edge. The final composite keeps the original street.](docs/images/replacement_masks.webp)

| Mask | What the selected area means |
| --- | --- |
| `original_mask` / `generated_mask` | The old and new silhouettes. Include the old outline so a smaller replacement doesn't leave part of the original person behind. |
| `exclude_mask` | Keep this person or object from the original wherever the replacement doesn't cover it. |
| `mask` / `measure_mask` on **Match Film Optics** | Apply corrections inside `mask`. Sample edges inside `measure_mask`. Leave both disconnected to match a whole shot. |
| `region` on **Film Grain Match** | This mask selects which part of the render to keep. The `film` input supplies the surrounding pixels. In 08 and 08b, the same matte also limits motion blur. |
| `coverage` on **Write Video** | Include every change that must survive a source-size export, including soft edges, cleanup, and shadows. In 08 and 08b, **Grow Mask** adds 24 pixels around the matte. |
| `cleanup` / `valid` / `gaps` on **Temporal Clean Plate** | `cleanup` shows the contribution from other frames. `valid` also counts untouched background. `gaps` marks what still needs filling, ready for an inpainting model. |

### Measurement modes

**Match Film Optics** and **Film Grain Match** share a **measurement** control. Try both in [Example 03](#03-finish-a-generated-shot).

| Choose | What happens when you press Run |
| --- | --- |
| **Automatic** (default) | Measures the first shot and updates the controls when the inputs change. Switch to **Manual** before editing the measured values or the next run will replace your edits. |
| **Measure once** | Fills in the controls and switches to **Manual** after a successful measurement. Check the report for skipped effects. |
| **Manual** | Keeps your values. **Adjusted** means you edited a measured value. **Inputs changed** means the settings came from different footage or measurement settings. The report lists what changed. |

![Match Film Optics updated automatically for a new render. Film Grain Match kept the manual gains and flagged the changed render beside Remeasure.](docs/images/measurement_modes.png)

Here the render changed. **Match Film Optics** measured it again. **Film Grain Match** kept the adjusted `mid_gain` of 0.78. To replace those settings, click **Remeasure**, then **Run**. The button waits for the next run, so you can update both nodes before exporting. [See what triggers a measurement and how older workflows open.](docs/nodes.md#measurement-modes)

### Match film optics

1. Connect the generated or composited frames to **images** and a reference with similar lighting and detail to **film**. Use one continuous take per input, in sRGB. The frames do not need to line up. For lens shifts, use the full camera framing so the center of the image is also the center of the lens.
2. Choose **Measure once** and press **Run**. The node samples up to eight frames from each input and fills in six controls. The report shows the render and reference estimates at the analysis size, followed by the correction in output pixels.
3. Check bright edges, saturated details and the corners at full size. Lower **strength** to mix back the original.

<details>
<summary>Local measurements, controls, and detection limits</summary>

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

In **Manual**, you can disconnect **film** and set any effect to zero to disable it. Reconnect **film** before measuring again. If only some effects can be measured, the others reset to zero. If none can be measured, the frames, controls, and mode stay unchanged.

Each effect needs consistent measurements in at least two thirds of the sampled frames in each clip. For fine edges, the node samples tiles at the smaller clip's resolution. Bloom and halation use a wider view capped at 960 pixels on the long edge. Motion blur and focus changes can affect the result. In [Example 03](#03-finish-a-generated-shot), **Match Film Look** handles tone with **soften** at its default of 0. **Match Film Optics** handles edge softness. Run grain last so the blur leaves it intact.

Automatic matching only adds missing effects. It skips unreliable measurements and leaves stronger existing effects alone. The estimates depend on scene content. A colored sign alone cannot establish that a lens splits colors, and an overexposed sky can hide the shape of a halo.

</details>

### Replace a person

1. **Track both clips.** Use **SAM3 Video Track** (core) on the original subject and again on the render. Connect the render track and original subject's mask to **Pick Tracked Person**. It selects the person who overlaps the original.
2. **Blend the replacement.** In **Replacement Composite**, connect the two subject masks to `original_mask` and `generated_mask`. Use `original_props_mask` for objects the original person holds or wears and `exclude_mask` for bystanders. Leave `grain` at `0` for now.
3. **Optionally refine the face.** Follow the head with **Person Crop** and use **Detail Strength Mask** to target features such as eyes and glasses. Refine at low denoise (`0.4` worked well), then use **Paste Crop** to put the crop and mask back in frame coordinates. Feed that mask to **Image Composite Masked** (core).
4. **Finish inside the matte.** Run **Match Motion Blur**, then **Film Grain Match**, both masked to the composite's matte.
5. **Export** with **Write Video**.

Try [Example 08b](#08b-composite-with-saved-masks) to start at step 2 with saved masks. [Example 08](#08-composite-a-replacement-render) tracks people in the same clips. [Example 05](#05-replace-a-person) generates a replacement using H3-Image and Viggle Remake.

### Regenerate a region on a moving camera

![Example 01 step by step: stabilized canvas, SAM 3 car masks, Clean Static Area, and the restored, grained result](docs/images/recipe_region.jpg)

1. Run **Track Camera** with the target region masked out, then **Stabilize** with margins enabled so the region holds still without clipping frame edges.
2. Run **Clean Static Area** with per-frame SAM 3 masks to rebuild static background behind moving occluders (such as passing cars).
3. Subtract the cleaned area from your region using **MaskComposite** (core) so the generative model only redraws what's still missing.
4. Cut out the working region with **Crop a Fixed Box**, run your generative model, and stitch the output back with **Paste Crop**. Set `box_from` to `mask` to fit the box around your region. For that, turn off `mark_unseen` on **Stabilize**, or the canvas margins count as part of the mask.
5. Run **Restore Camera Move** with the same track so the regenerated material moves with the original camera. Then run **Composite to Source Resolution** with the stabilized coverage, so the pixels outside the region stay the original film instead of being resampled twice.
6. Finish with **Match Motion Blur**, **Film Grain Match** (with `region` connected, so only the region gets grain), and **Write Video**.

[Example 01](#01-remove-traffic-from-a-film-shot) (shown above) skips steps 3 and 4 because it only removes traffic. It cleans the whole frame, then connects the grown car masks to `region` on **Film Grain Match** to keep the film outside the repair. [Example 06](#06-change-a-sign-in-a-moving-shot) skips steps 2 and 3 because nothing crosses in front of the sign, and runs two H3 passes in step 4 (a half-size preview followed by MiniMax H3 Pro's Region Hi-Res Latent). It also skips **Film Grain Match**, since the `0.4`-denoise hi-res pass keeps the film's own grain.

### Finish a generated shot

For a single node with a switch for each pass, use [Finish Shot](#11-finish-a-shot-in-one-node). To tune the passes individually, see [each pass on the same frame](#03-finish-a-generated-shot) and follow these steps.

1. **Set the output size.** If the render needs upscaling, options include RTX Video Super Resolution ([ComfyUI Nvidia VFX Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes)) and [Topaz API](https://github.com/bardisty/comfyui-topaz-api) with your own key.
2. **Match tone and optics.** Run **Match Film Look** with `soften` at `0`. Raise `color_strength` from its default of `0` if you also want to match the reference's color cast and saturation. Follow with [Match Film Optics](#match-film-optics) for edge softness and lens effects.
3. **Add shutter blur and grain.** Run **Match Motion Blur**, then **Film Grain Match** with `region` disconnected for the whole shot. The reference can be shorter or a different size. The node scales the grain to the picture and processes every frame.
4. **Export** with **Write Video**.

[Example 02](#02-continue-a-film-shot-with-minimax-h3) uses **Match Film Look** for softness. [Example 03](#03-finish-a-generated-shot) uses the separate optics pass. For a shot **without a film reference**, follow [Example 07](#07-add-film-grain-to-a-generated-shot) and run **Match Motion Blur** followed by **Film Grain** with your choice of stock and gauge.

## Nodes

Search for **FilmComp** in the node menu. The [full node reference](docs/nodes.md) includes screenshots, controls, and sample reports.

| Group | Which node should I use? |
| --- | --- |
| <a name="camera-filmcompcamera"></a>[Camera](docs/nodes.md#camera-filmcompcamera) | **Track Camera** → **Stabilize** → edit → **Restore Camera Move**. Use **Composite to Source Resolution** to recover detail from a processed crop. |
| <a name="clean-plates-filmcompplate"></a>[Clean plates](docs/nodes.md#clean-plates-filmcompplate) | **Clean Static Area** takes the median of unobstructed pixels on a still or stabilized background. **Temporal Clean Plate** borrows nearby frames for each repair and can follow motion. Use **Shadow Extract** and **Shadow Composite** to transfer a shadow. |
| <a name="cropping-filmcompcrop"></a>[Cropping](docs/nodes.md#cropping-filmcompcrop) | **Person Crop** follows a subject. **Crop a Fixed Box** holds a rectangle still. **Inpaint Crop** fits a removal mask to a model. Reuse a crop with **Crop With Box** and return it with **Paste Crop**. |
| <a name="mattes-filmcompmatte"></a>[Mattes](docs/nodes.md#mattes-filmcompmatte) | **Pick Tracked Person** isolates one person. **Detail Strength Mask** controls where refinement applies. **Mask Present** lets a switch skip empty masks. |
| <a name="compositing-and-finishing"></a><a name="blend-and-repair"></a>[Blend and repair](docs/nodes.md#blend-and-repair) | **Replacement Composite** blends a subject into the shot. **Detail Composite** transfers fine texture. **Frame Patch** repairs a single frame. |
| <a name="match-tone-optics-and-motion"></a>[Tone, optics, and motion](docs/nodes.md#match-tone-optics-and-motion) | **Match Film Look** adjusts tone and optionally color. **Match Film Optics** handles softness and lens effects. **Match Motion Blur** adds shutter blur. |
| [Check Shot](docs/nodes.md#check-shot) | Find possible cuts, clipping, frozen grain, and existing motion blur. Compare sharpness and grain against film or a saved profile. |
| [Finish Shot](docs/nodes.md#finish-shot) | Match a reference or film profile, add motion blur, and finish with grain. With a render alone, choose a stock preset. |
| [Finish Video](docs/nodes.md#finish-video) | Finish a long video file in chunks and save one continuous master and review copy. |
| [Inspect Repair](docs/nodes.md#inspect-repair) | Check mask edges, find gaps in a clean plate, and jump to frames with changes outside the intended area. |
| [Film profiles](docs/nodes.md#film-profiles) | **Analyze Film** measures a reference for **Apply Film Profile** or **Finish Shot**. **Save Film Profile** and **Load Film Profile** carry the measurements between workflows. |
| <a name="choose-a-grain-node"></a>[Grain](docs/nodes.md#choose-a-grain-node) | Use **Film Grain Match** with a reference or **Film Grain** with a stock preset. Add grain last. |
| [Output](#output) | **Working Resolution** sets the processing size. **Preview Video** plays a clip. [**Compare Video**](#compare-video) lets you wipe between two versions. **Write Video** saves the deliverables. |

### Output

For a full shot, connect the finished frames and their frame rate to **Write Video**. Connect `audio` separately for sound. The defaults write a 10-bit ProRes 422 HQ master, an H.264 review copy, and a JSON sidecar. Drop any of the three on ComfyUI's canvas to open the workflow that made it. The workflow includes your prompts, so turn off `embed_workflow` before you export a video for someone else, and keep the JSON file. Running ComfyUI with `--disable-metadata` leaves the workflow out of all three.

The file has the size of the frames you connect. Set it with `working_resolution` when you load the clip, or choose **source** there to keep the clip's own size.

For a local edit on larger footage, connect `source` from **Working Resolution** and a [coverage mask](#which-mask-goes-where) to **Write Video**. Connect `track` only if that mask is on a stabilized canvas. Compare [04 without a track](#04-remove-a-person-and-their-cast-shadow) and [06 with one](#06-change-a-sign-in-a-moving-shot).

See [output formats and alpha handling](docs/nodes.md#output) for ProRes 4444 elements and FFV1 archives, or [Video I/O](#video-io) for color conversion and frame rates.

### Load a frame range

**Working Resolution** controls which frames enter the workflow. **Compare Video** controls which of those frames you see in the preview.

To try the sharper part of the convertible render in [Example 11](#11-finish-a-shot-in-one-node), skip the soft opening frame and process frames 50 through 61.

1. On **Render resolution**, set `start_frame` to `50` and `frame_count` to `12`. Leave the reference clip as it is.
2. Check **Estimated image RAM**. At 1024×768, the estimate drops from 810 MiB for all 90 frames to 108 MiB for 12. If a warning appears, try the suggested resolution or frame count.
3. Leave **Compare Video** as it is. Its `start_frame` of 50 is past the end of these 12 frames, so the preview starts at the first one, which is source frame 50.
4. Press **Run**. **Write Video** saves just the 12 selected frames. Their sound comes from the `audio` output of **Render resolution**, which has to reach **Write Video**.

| Before Run | After Run |
| --- | --- |
| ![Render resolution estimates 108 MiB for 12 frames at 1024×768.](docs/images/working_memory.png) | ![Render resolution reports source frames 50 to 61 loaded and 108 MiB for the working images.](docs/images/working_frame_range.png) |

The estimate covers this node's images. The reference and later processing use additional RAM. Set both range controls on **Render resolution** back to `0` to load the whole shot. [See how RAM warnings work and how to align masks, audio, and source-size exports.](docs/nodes.md#working-resolution)

**Variable frame rate.** **Working Resolution** and **Finish Video** count frames in playback order and cut audio at the selected timestamps. Each frame plays once at the average rate for that range. If timing matters within the shot, such as for lip sync, [convert the clip to a constant frame rate first](docs/nodes.md#variable-frame-rate).

## Tips

### What works best

| If you see… | Try this first |
| --- | --- |
| A background that slides after stabilization | Track the surface closest to the edit. With strong parallax, a single camera transform can't hold near and far objects still together. |
| A ghost left after removal | Inspect `valid` on **Temporal Clean Plate**. Extend the search if the background becomes visible later. If it never appears, use [ProPainter or VOID](#04-remove-a-person-and-their-cast-shadow) for those gaps. |
| A bystander changing with the subject | Check both tracks in yellow and protect the bystander with `exclude_mask`. |
| No visible color change | **Match Film Look** adjusts tone by default. Raise `color_strength` from 0 to match color cast and saturation. |
| Smears or too much grain | Lower `shutter` on footage that already has motion blur. Check the master at full size and add grain only once. |

<details>
<summary>Compositing terms</summary>

- The **plate** is the original shot. A **clean plate** shows the background with the subject removed. A **donor frame** supplies background for a repair.
- A **matte** controls how much of a layer appears at each pixel. A **holdout** protects an area or a range of frames. **Coverage** marks all edits to keep when writing at source resolution.
- **Halation** is a warm fringe around a bright edge. **Bloom** is a broader glow.

</details>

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

- In **Film Grain Match**, choose **Measure once** to get starting values for the gains and tone levels. Tune by eye on the encoded video.
- **Film Grain Match** measures grain by brightness in a ring around the region. If your region is much darker or brighter than its immediate surroundings (such as a dark sign against a bright sky), widen `measure_ring` until the report has enough matching tones to compare.

**Choose and tune a film stock**

- **Film Grain** works in film units, so the same stock and gauge look the same at 1080p and 4K, and a smaller gauge gives bigger, stronger grain (8 mm is very grainy, 65 mm barely). `size` and `strength` adjust from there.
- [Compare all 12 presets](#choose-a-grain-preset) on the same frame. Try `35 mm color, pushed` for more grain in the shadows or `16 mm black-and-white, newsreel` for neutral grain in brighter midtones.
- The measured stock was fitted to 1024 px scans, so its finest detail is extrapolated. If its grain looks too soft on a 4K master, lower `size`.

**Check the encoded master**

- **Preview Video** keeps only about a quarter of the finest grain. Inspect the change at **100%** in [**Compare Video**](docs/nodes.md#compare-video), then check the encoded master for the final result.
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
