<p align="center"><img src="docs/images/icon.png" width="128" alt="FilmComp"></p>

<h1 align="center">FilmComp</h1>

<p align="center">
  <a href="#installation">Install</a>&emsp;
  <a href="#examples">Examples</a>&emsp;
  <a href="#recipes">Recipes</a>&emsp;
  <a href="#nodes">Nodes</a>&emsp;
  <a href="#tips">Tips</a>
</p>

AI-generated video gives itself away the moment you cut it into real film. The grain stays frozen, blacks sit at the wrong level, fast motion looks too sharp, and edited patches slide against a moving camera.

FilmComp is a ComfyUI node pack for fixing that. Whether you're replacing a person, regenerating part of a moving shot, removing objects, or cutting in a full generated clip, it matches the footage's camera motion, tone, softness, shutter blur, and grain, then writes 10-bit masters ready to edit back into the film. It works with any model.

![A 1959 film shot wiping to its traffic removed, and a generated continuation of another shot wiping from the raw render to the finished one](docs/images/before_after.webp)

Measured results from the included 16 mm examples:

- On a MiniMax H3 continuation of a 1959 shot, the raw render had only 20-31% of the film's frame-to-frame moving grain. **Film Grain Match** brought it to 92-109% across darks, mid-tones, and highlights.
- **Match Film Look** lifted the render's black point from 0.023 to the film's 0.032 and softened it by 1.9 px so its fine-to-coarse detail ratio matched the film (0.70 down to 0.50).
- In the traffic-removal example, **Track Camera**, **Stabilize**, and **Clean Static Area** cleared passing cars from a shot with up to 77 px of camera drift, and **Restore Camera Move** put the original camera motion back.

![Moving grain by tone compared against the original film: raw H3 render vs. after Film Grain Match](docs/images/grain_by_tone.jpg)

## Installation

### Requirements

- **ComfyUI** on a recent version (tested on 0.47.4). FilmComp uses ComfyUI's current node API and built-in SAM 3 nodes, which older versions don't have.
- **A SAM 3 checkpoint** for workflows that track or mask objects, such as [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) (1.7 GB) in `ComfyUI/models/checkpoints/`. The example workflows prompt to download it automatically if it's missing.

### ComfyUI-Manager

Search for **FilmComp** in ComfyUI-Manager, install it, and restart ComfyUI.

> [!NOTE]
> The Comfy Registry's automated scanner occasionally flags FilmComp, as it does with many custom node packs. ComfyUI-Manager still installs flagged packs when ComfyUI only listens on localhost (the default). If your ComfyUI binds to a network address such as `--listen 0.0.0.0`, add `filmcomp` to `nodepack-whitelist.list` next to ComfyUI-Manager's `config.ini`, or install manually below.

### Manual install

Clone the repository into `ComfyUI/custom_nodes/` and install its dependencies using ComfyUI's Python environment:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bardisty/comfyui-filmcomp.git
pip install -r comfyui-filmcomp/requirements.txt
```

## Examples

| Node color | What it does |
| --- | --- |
| **🔵 Blue** | Adjust these settings for your own shot. |
| **🟢 Green** | Check temporary previews and comparisons. Toggle with `Ctrl+M`. |
| **🔴 Red** | Save files to the output folder, including masters and review copies. |
| **🟠 Orange** | Run the sampler to generate or refine the result. |
| **⚫ Black** | Load models and weights. |
| **⚙️ Gray** | Process frames or route data between steps. |
| **🟤 Brown** | Read setup instructions and troubleshooting tips. |

All nine examples are complete workflows built on public-domain 16 mm footage. The workflows include **Preview Video** nodes so you can see what each step does. If you want to test FilmComp right away without downloading large video models, start with [Example 03](#03-finish-a-generated-shot).

1. Open a workflow from ComfyUI's template browser under **filmcomp** (**comfyui-filmcomp** if you installed via `git clone`), or download any `.json` file below and drag it onto the canvas. Templates open zoomed out to fit the full graph, so zoom into the **01 READ** or **Start here** group on the left and read its **Start here** note. Blue nodes are the ones to set for your own shot.
2. Download the example's clip(s) into `ComfyUI/input/`. Direct download links are listed under each example and inside the workflow's first note.
3. Queue the workflow. ComfyUI prompts to download any missing models automatically, or you can fetch them ahead of time from the [Models](#models) table.

| Example | Extra requirements | Time (RTX 5080) |
|---|---|---|
| [01 Remove traffic from a film shot](#01-remove-traffic-from-a-film-shot) | SAM 3 | 190 s |
| [02 Continue a film shot with MiniMax H3](#02-continue-a-film-shot-with-minimax-h3) | [MiniMax H3 models](#models) | 170 s |
| [03 Finish a generated shot](#03-finish-a-generated-shot) | None (FilmComp only) | 70 s |
| [04 Remove two cyclists from a moving shot](#04-remove-two-cyclists-from-a-moving-shot) | SAM 3 | 85 s |
| [05 Replace a person](#05-replace-a-person) | [MiniMax H3 models](#models), SAM 3.1, MiniMax H3 Pro, Photo Finish, KJNodes | 436 s with face pass |
| [06 Change a sign in a moving shot](#06-change-a-sign-in-a-moving-shot) | [MiniMax H3 models](#models), SAM 3, MiniMax H3 Pro, KJNodes | 330 s |
| [07 Add film grain to a generated shot](#07-add-film-grain-to-a-generated-shot) | None (FilmComp only) | 20 s |
| [08 Composite a replacement render](#08-composite-a-replacement-render) | SAM 3 | 160 s |
| [09 Advanced character replacement with MiniMax H3](#09-advanced-character-replacement-with-minimax-h3) | [MiniMax H3 models](#models), SAM 3.1, MiniMax H3 Pro, KJNodes, Claude or Qwen3-VL 8B | varies with face pass |

### 01 Remove traffic from a film shot

![The 1959 shot with passing cars, next to the result with the traffic removed](docs/images/example_traffic.webp)

Clears passing cars from a 1959 highway shot without using a generative model. SAM 3 tracks the cars, **Track Camera** and **Stabilize** hold the background steady, and **Clean Static Area** replaces the traffic with the median pixels from unobstructed frames. **Restore Camera Move** puts back the original camera drift, and **Film Grain Match** adds moving grain where the cars were. Away from the cars and the feathered edge around them, the frame stays the original film.

- Workflow: [01_remove_traffic_from_a_film_shot.json](examples/01_remove_traffic_from_a_film_shot.json)
- Clip: [traffic.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/traffic.mp4)

Here is the core of the graph in ComfyUI, from the SAM 3 car masks through **Film Grain Match**. The video loader, the SAM 3 model and prompt, the mask of the area to clean, the previews and Write Video are left out, which leaves some inputs unconnected in this picture:

<img src="docs/images/example_workflow.webp" width="880" alt="Example 01's core nodes in ComfyUI: SAM 3 tracks the cars, then Track Camera, Stabilize, Clean Static Area, Restore Camera Move, the cars' mask grown 24 px, and Film Grain Match wired together">

### 02 Continue a film shot with MiniMax H3

![The end of the 1959 shot cutting into its continuation: the raw H3 render vs. the same frames finished with FilmComp](docs/images/example_continue.webp)

Extends a 1959 shot from its final frame using MiniMax H3 (the models from ComfyUI's H3 image-to-video template), then runs **Match Film Look**, **Match Motion Blur**, and **Film Grain Match** so the cut into the generated footage holds up against the original film.

- Workflow: [02_continue_a_film_shot_with_h3.json](examples/02_continue_a_film_shot_with_h3.json)
- Clip: [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4)

### 03 Finish a generated shot

Uses Example 02's pre-rendered H3 clip. Compare previews after **Match Film Look**, **Match Film Optics** and **Match Motion Blur**, then see the result with **Film Grain Match**. Because it needs only FilmComp, it's the fastest way to try the pack.

- Workflow: [03_finish_a_generated_shot.json](examples/03_finish_a_generated_shot.json)
- Clips: [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4) and [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible_h3_render.mp4)

### 04 Remove two cyclists from a moving shot

![The 1950 pan along the Nyhavn quay with two cyclists, next to the same pan with the cyclists removed](docs/images/example_cyclists.webp)

Removes two cyclists from a 1950 panning shot along the Nyhavn quay in Copenhagen without a generative model. **Temporal Clean Plate** (with `camera` set to `moving`) follows the pan via optical flow and fills the masked area with the real quay, railing, and road from earlier and later frames.

- Workflow: [04_remove_cyclists_from_a_moving_shot.json](examples/04_remove_cyclists_from_a_moving_shot.json)
- Clip: [nyhavn_cyclists.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/nyhavn_cyclists.mp4)

### 05 Replace a person

![The 1950 carriage ride with the young man, next to the result with an older man in his place](docs/images/example_replace.webp)

To inspect the tracked head, moving crop or raw face render, select the corresponding muted green preview and press Ctrl+M. Mute these previews again when skipping face refinement.

Replace the young man on a 1950 Paris carriage ride with an older man while keeping the woman beside him and the moving street intact. The workflow follows the [Replace a person](#replace-a-person) recipe.

1. H3-Image repaints a single reference frame.
2. MiniMax H3 Pro's **Remake Chunked Sampler** uses Viggle Remake's swap LoRA to carry the repaint through the shot. The frame selected in 02 also sets the keyframe pin in 03.
3. **Replacement Composite** puts him back onto the footage.
4. An H3 `ref2va` pass refines his face. Turn off **Change: refine the face** to skip it.

The Paris clip fits one 124-frame window. Group 03 uses a six-step swap at 640x480. FilmComp fits the result to the 1024x768 plate for compositing. Both modes use the same editable Remake prompt, with the repainted frame as `<Picture 1>`. No prompt model or API key is required.

**Use a reference photo**

1. In group 02, turn on **Change: use a photo of the new person**.
2. Load a clear photo of a man or try the included 1943 Kodachrome of a garage mechanic. The prompts are already set up for this.

H3-Image matches the person to the shot's lighting, focus and grain. The face pass uses the photo as an extra reference. To try compositing with an included render, see [Example 08](#08-composite-a-replacement-render).

**Requirements**

- [MiniMax H3 models, the Viggle Remake swap LoRA and SAM 3.1](#models)
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) for Set and Get
- [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) v0.8.0 or later
- [Photo Finish](https://github.com/bardisty/comfyui-photo-finish)

- Workflow: [05_replace_a_person.json](examples/05_replace_a_person.json)
- Clip: [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage.mp4)
- Photo (for photo mode): [garage_mechanic.jpg](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/garage_mechanic.jpg)

### 06 Change a sign in a moving shot

![The 1959 freeway sign reading Pasadena and Harbor Freeway, next to the result reading Hollywood and Ventura Freeway](docs/images/example_sign.webp)

Changes an overhead freeway sign in a drifting 1959 shot from "Pasadena / Harbor Freeway" to "Hollywood / Ventura Freeway". It follows the [Regenerate a region on a moving camera](#regenerate-a-region-on-a-moving-camera) recipe and uses MiniMax H3 Pro's Region Hi-Res Latent for the hi-res pass.

**Requirements**

- MiniMax H3 models and the SAM 3 checkpoint
- [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) v0.7.0 or later
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)

- Workflow: [06_change_a_sign_in_a_moving_shot.json](examples/06_change_a_sign_in_a_moving_shot.json)
- Clip: [freeway_sign.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/freeway_sign.mp4)

### 07 Add film grain to a generated shot

Adds 16 mm film grain to the same included H3 render as Example 03, but with no film to match: **Match Motion Blur**, then **Film Grain** with the `16 mm color, 1950s (measured)` stock. Use this pipeline when a generated shot isn't cut into any film and only needs to look shot on film. Compare its result with Example 03's, which matches the real film shot instead. It needs only FilmComp.

- Workflow: [07_add_film_grain_to_a_generated_shot.json](examples/07_add_film_grain_to_a_generated_shot.json)
- Clip: [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible_h3_render.mp4)

### 08 Composite a replacement render

![The original 1950 carriage ride, the raw Viggle-Animate render, and the new man composited onto the real film](docs/images/example_composite.webp)

This example uses a saved render from the earlier Viggle-Animate version of Example 05 in photo mode. The replacement model redrew the whole frame, making the woman and the Paris street in the middle image warmer and more saturated than the 1950 film on the left.

1. SAM 3 tracks people in both clips.
2. **Pick Tracked Person** isolates the new man.
3. **Replacement Composite** fits the matte to his outline and matches his color and sharpness to the film. The woman and street stay untouched.
4. **Match Motion Blur** and **Film Grain Match** finish only the area inside that matte.

To use your own clip from Wan Animate, VACE, or another model, load it in place of the included render and update the SAM 3 prompts for whoever you're replacing. It follows the [Replace a person](#replace-a-person) recipe without the optional face refine, and requires only FilmComp and the SAM 3 checkpoint.

- Workflow: [08_composite_a_replacement_render.json](examples/08_composite_a_replacement_render.json)
- Clips: [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage.mp4) and [paris_carriage_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage_render.mp4)

### 09 Advanced character replacement with MiniMax H3

![The replacement matte in yellow and the finished Santa](examples/09_advanced_character_replacement_with_minimax_h3.jpg)

Replace a dancer with Santa while keeping the original camera movement. This builds on [Example 05](#05-replace-a-person) and [Example 08](#08-composite-a-replacement-render).

Install [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) and [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes). The same workflow appears as [MiniMax H3 Pro Example 12](https://github.com/bardisty/comfyui-minimax-h3-pro#12-composite-santa-back-into-the-film), with a guide to the swap and hi-res settings.

Use FilmComp 0.4.0 or later and MiniMax H3 Pro 0.8.0 or later. Restart ComfyUI after updating. Check for the `cleanup` output on Temporal Clean Plate in 08 and the `face_mask` input on Detail Composite in 13.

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

**Prompt setup**

**Claude (default)** sends sample frames and reference images to Anthropic. [Set up credentials](https://github.com/bardisty/comfyui-minimax-h3-pro#credentials) before running. API charges may apply.

**To write prompts locally**

1. Put [Qwen3-VL 8B](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) in `ComfyUI/models/text_encoders/`.
2. In 05, select **Optional local writer** and press Ctrl+B to enable it.
3. Set `provider` to `local LLM (llm input)` on both prompt writers in 05 and 11.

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

- [Open the workflow](examples/09_advanced_character_replacement_with_minimax_h3.json)
- [Download dancer_1949.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/dancer_1949.mp4)
- [Watch the finished composite](docs/images/santa_filmcomp.mp4)

### Models

Every workflow stores download metadata for its models, so ComfyUI prompts to download missing files automatically. If you prefer to fetch them manually, place each file in the listed folder under `ComfyUI/models/`:

| File | Folder | Size | Examples |
|---|---|---|---|
| [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) | `checkpoints` | 1.7 GB | 01, 04, 05, 06, 08, 09 |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 02, 05, 09 |
| [`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | `loras` | 2.0 GB | 02 |
| [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | `vae` | 0.6 GB | 02, 05, 09 |
| [`qwen3vl_8b_fp8_scaled.safetensors`](https://huggingface.co/Comfy-Org/Boogu-Image/resolve/main/text_encoders/qwen3vl_8b_fp8_scaled.safetensors) | `text_encoders` | 10.6 GB | 09 (optional local prompts) |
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
- Examples 04, 05, and 08 use [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window) (Kenneth Richter for Linjebuss, 1950), also from the Prelinger Archives.
- Example 05's photo mode and Example 08's render use [*Garage mechanic near Newark, N.J.*](https://www.loc.gov/pictures/item/2017878857/) (Marjory Collins for the Office of War Information, 1943), from the Library of Congress FSA/OWI color photographs.
- Example 09 uses [*Exercise and Health*](https://archive.org/details/Exercise1949) (Coronet, 1949) from the Prelinger Archives.

All four sources are in the public domain.

## Recipes

In compositing, order of operations usually matters more than tweaking any single slider. Here are the three main pipelines FilmComp is built around (`(core)` marks built-in ComfyUI nodes).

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

1. Track the original subject with **SAM3 Video Track** (core) (for example, `"man"`), and track the rendered replacement (for example, `"person"`). Feed the render track and original mask into **Pick Tracked Person** to isolate the right subject by overlap so everyone else stays real film.
2. Composite the render onto the plate with **Replacement Composite**. Pass both mattes, any held props, and other people as `exclude_mask`. Leave `grain` at its default of `0` so grain goes on once at the end.
3. *(Optional face refine)* Crop the new head with **Person Crop**, build a **Detail Strength Mask** (such as eyes and glasses only, or full strength on the head with lighter strength on the mouth), and refine the crop at low denoise (`0.4` worked well). **Paste Crop** puts the crop back and maps your crop-space mask into frame space. Blend with that mask in **Image Composite Masked** (core) so only the refined area changes.
4. Run **Match Motion Blur**, then **Film Grain Match**, both masked to the composite's matte.
5. Export with **Write Video**.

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

1. Upscale the render to match the film's resolution with RTX Video Super Resolution ([ComfyUI Nvidia VFX Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes)) or **Topaz Video Upscale**.
2. Run **Match Film Look** (its default **soften** of 0 leaves edge softness to **Match Film Optics**), **Match Film Optics**, **Match Motion Blur**, and **Film Grain Match**, passing a reference shot from the same film and leaving `region` unconnected. The reference can be shorter than the render or another size: **Film Grain Match** grains every frame and keeps the grain's size in the picture.
3. Export with **Write Video**.

If the shot doesn't cut into any film (a fully generated piece meant to look shot on film), there's no reference to match. In step 2, run **Match Motion Blur** and then **Film Grain** instead, choosing a stock and gauge, as [Example 07](#07-add-film-grain-to-a-generated-shot) does.

See [Example 02](#02-continue-a-film-shot-with-minimax-h3) and [Example 03](#03-finish-a-generated-shot).

## Nodes

[Camera](#camera-filmcompcamera) (4)&emsp;[Clean plates](#clean-plates-filmcompplate) (4)&emsp;[Cropping](#cropping-filmcompcrop) (5)&emsp;[Mattes](#mattes-filmcompmatte) (3)&emsp;[Compositing](#compositing-and-finishing) (8)&emsp;[Output](#output-and-upscaling) (4)

Nodes that measure the footage print a live report directly on the node after each run. Reports include camera path stats, crop scale factors, clean-plate coverage, grain measurements by tone, and warnings (for example, if a locked-off clean plate detects camera movement). **Track Camera**, **Match Film Look**, **Match Film Optics**, **Match Motion Blur**, **Film Grain Match**, **Film Grain**, and **Topaz Video Upscale** also expose a `report` string output.

Each group below has a collapsed screenshot of its nodes in ComfyUI. The reports in them come from runs of Examples [01](#01-remove-traffic-from-a-film-shot), [03](#03-finish-a-generated-shot), and [07](#07-add-film-grain-to-a-generated-shot).

### Camera (`FilmComp/Camera`)

- **Track Camera** tracks background features outside an exclude mask and solves each frame's transform against a single reference frame, so tracking error doesn't build up over the shot. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Stabilize** warps frames and an optional mask onto the reference frame to lock the camera down, adding canvas margins by default so no frame edges get clipped. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Restore Camera Move** applies the inverse track to put the original camera motion back. *(Examples [01](#01-remove-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot))*
- **Composite to Source Resolution** puts a finished proxy replacement back on the original full-size plate. Connect the proxy after Restore Camera Move, its camera track and the stabilized cleanup coverage. Include any ground edits in that mask. The plate and proxy must share framing and timing. To recover detail, also connect the decoded crop before Paste Crop, its tracking box and the stabilized blend mask after holdouts. Use this with a crop pasted at its original tracked coordinates. A second alignment or scale adjustment will move the blend away from the crop. The node keeps the proxy's tone and restores fine detail from the crop. Pixels outside the feathered coverage stay on the source plate.

![A stabilized shot: the picture holds still while the film frame's outline moves around the padded canvas](docs/images/stabilize.webp)

<details>
<summary>Screenshot</summary>

<img src="docs/images/nodes_camera.webp" width="878" alt="Track Camera, Stabilize, Restore Camera Move, and Composite to Source Resolution in ComfyUI, with Track Camera's and Stabilize's reports from Example 01">

</details>

### Clean plates (`FilmComp/Plate`)

- **Temporal Clean Plate** rebuilds the real background behind a removed person from neighboring frames. Use `moving` for pans or tracking shots that need optical flow. On a tripod or stabilized shot, use `locked off` to enable three optional controls. **subpixel_align** corrects small background translations before averaging donor frames. **luma_match** adjusts brightness from the visible background around the repair. **edge_feather** blends outside the full removal area, including **grow**, so the performer stays covered wherever a donor is available. The **cleanup** mask shows how much came from other frames. The **valid** mask also includes untouched background. Leave these controls off to keep the previous behavior. *(Example [04](#04-remove-two-cyclists-from-a-moving-shot))*
- **Shadow Extract** estimates the fraction of light blocked by a cast shadow in an sRGB render. Feed it a tracked shadow mask and exclude the foreground subject. The sampling radius should reach lit ground of the same material. Increase softness if rendered texture appears in the density mask. A fully occluded neighborhood has no lighting reference and contributes no shadow.
- **Shadow Composite** applies that density to an sRGB plate in linear light. At strength 1, a density of 0.6 leaves 40% of the original light. Feed a clean background directly, or connect the old shadow's removal mask together with **Temporal Clean Plate** and its **valid** output. Grow the clean plate a few pixels beyond the repair feather. Pixels with zero validity keep their source content before relighting. Check for residual shadows during long holds and extend the temporal search if needed.

- **Clean Static Area** removes moving objects from a static background by taking each pixel's median over the frames where nothing covers it, with optional neighbor inpainting (`fill_unseen`) for pixels that are never clear. Connect the camera track on a stabilized canvas so each frame only contributes inside its valid footprint. *(Example [01](#01-remove-traffic-from-a-film-shot))*

![Clean Static Area on Example 01: SAM 3 masks the cars, then the median over unobstructed frames clears the road](docs/images/clean_plate.webp)

<details>
<summary>Screenshot</summary>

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
<summary>Screenshot</summary>

<img src="docs/images/nodes_crop.webp" width="755" alt="Person Crop, Crop a Fixed Box, Crop With Box, Inpaint Crop, and Paste Crop in ComfyUI">

</details>

### Mattes (`FilmComp/Matte`)

- **Pick Tracked Person** extracts a single subject from a multi-person SAM 3 video track by selecting the object with the highest overlap against a reference mask. *(Examples [05](#05-replace-a-person), [08](#08-composite-a-replacement-render))*
- **Detail Strength Mask** generates a per-pixel strength map for face/detail refinement (such as full strength on the head with a gentler mouth weight, or only a band across the eyes and glasses), with optional `temporal_smooth` to clean up isolated SAM 3 dropouts. *(Example [05](#05-replace-a-person))*
- **Mask Present** checks whether a mask covers an area large enough to refine across at least `min_frames` frames, so a core **If/Else Switch** can skip a person or head pass cleanly when nobody is in the shot.

<details>
<summary>Screenshot</summary>

<img src="docs/images/nodes_matte.webp" width="710" alt="Pick Tracked Person, Detail Strength Mask, and Mask Present in ComfyUI">

</details>

### Compositing and finishing

- **Replacement Composite** (`FilmComp/Composite`) composites a re-rendered person or frame onto the original plate. It matches color, tone, sharpness, and black level, snaps the matte to the new subject's edges, and fills gaps left by the original person from neighboring frames. Supports `per frame`, `whole shot`, and `full frame` matte modes. Its `grain` defaults to 0 because **Film Grain Match** adds grain at the end. Raise it to 1.0, the footage's measured grain, when nothing grains after it. *(Examples [05](#05-replace-a-person), [08](#08-composite-a-replacement-render))*
- **Replacement Composite** accepts optional `holdout_frames` such as `47-55, 96-105`. These zero-based inclusive ranges preserve the original input and set the output matte to zero. Set `holdout_fade` to the number of transition frames on each side. For a face pass, use the underlying body composite as the original so turns retain the actor's hat and hair. Leave the field empty for a continuous blend.
- **Frame Patch** (`FilmComp/Plate`) copies a small region from an aligned donor frame into one target frame. Use zero-based frame numbers and enter a convex polygon as pixel pairs in perimeter order. Feather spans both sides of the boundary. Check the donor for moving objects and parallax. The node skips out-of-range frames. Recheck the patch after changes to the render, framing or timing.
- **Match Film Look** offers an optional `monochrome_print` finish for black-and-white scans. It applies a single reference midtone tint to the whole sequence, preserving the graded luminance. Leave it off for color footage.
- **Detail Composite** (`FilmComp/Composite`) transfers fine luminance detail from a refinement while preserving the base image’s color, broad shading and silhouette. Connect the pre-refinement shot to `original`, the pasted frames to `refined`, the pasted mask to `mask` and the original figure matte to `limit_mask`. Both shots must be aligned. For face refinement, connect a visible-face matte in full-frame coordinates to `face_mask`. Values above 0.5 are included before the inset. Use `holdout_frames` for inclusive zero-based ranges such as `10-18, 25-25`. The fade applies outside the protected frames. Increase `inset` for a wider protected rim. Reduce `radius` to transfer finer textures. Edge protection rejects mismatched contours. Motion protection responds to brightness changes between adjacent base frames, including flashes and camera motion. Use zero for unrelated stills. Preview `weight` through **Mask to Image** to see where the refinement contributes. Black preserves the base. Bright areas show the blend fraction, even if the two images have identical texture.
- **Match Film Look** (`FilmComp/Grade`) maps a generated shot's black point and highlight ceiling to a reference shot from the film with a smooth roll-off. Its `soften` defaults to 0 because **Match Film Optics** softens after it. Set it to -1 to blur until the render's fine-to-coarse detail ratio matches the film's, when **Match Film Optics** doesn't follow. *(Examples [02](#02-continue-a-film-shot-with-minimax-h3), [03](#03-finish-a-generated-shot))*
- **Match Film Look**'s `color_strength` also matches color, after the tone curve. It's off (0) by default. It measures the film's and the render's color cast in eight brightness bands, and how far colors spread around that cast, then moves the render toward both. On the Paris example the render's highlights were about 25 8-bit codes warmer than the film's, and its colors spread 1.8 times as far. At `1`, its mean chroma (CbCr) went from 12.9 to 7.3, against the film's 7.1, and every band's cast moved toward the film's. The cast is limited to about 15 codes per band and saturation to x0.5 to x1.25, so a reference shot in different light can't repaint the render. The report's `Color:` line shows what was applied. The cast fades to none beyond the darkest and brightest tones both clips show, and a tone between two they share takes a cast blended from those two. Clipped whites stay neutral, and luma stays put. `monochrome_print` ignores it.
- **Match Film Optics** (`FilmComp/Grade`) compares the generated shot with a film reference. It can match radial chromatic aberration, edge and color softness, bloom and halation. Use it after **Match Film Look** and before **Film Grain Match**. [How to match optics](#match-film-optics)
- **Match Motion Blur** (`FilmComp/Motion`) smears fast movement along its optical flow to mimic a film shutter while leaving still areas sharp. *(Examples [02](#02-continue-a-film-shot-with-minimax-h3), [03](#03-finish-a-generated-shot), [05](#05-replace-a-person), [07](#07-add-film-grain-to-a-generated-shot), [08](#08-composite-a-replacement-render))*
- **Film Grain Match** (`FilmComp/Grain`) adds frame-to-frame moving grain to a region or full shot across three grain sizes with the film's R/G/B color correlation. With `auto_detect` enabled, it measures the film first, writes the calibrated gains into the node's widgets, and prints a tone-by-tone comparison in its report. *(Examples [01](#01-remove-traffic-from-a-film-shot), [02](#02-continue-a-film-shot-with-minimax-h3), [03](#03-finish-a-generated-shot), [05](#05-replace-a-person), [08](#08-composite-a-replacement-render))*
- **Film Grain** (`FilmComp/Grain`) adds film grain to a shot that has no film to match. Pick a `stock` and a `gauge`: grain is made fresh every frame on the GPU, sized for the gauge and the frame size, partly colored, and strongest in the mid-tones, without lifting blacks or dulling whites. The `16 mm color, 1950s (measured)` stock is fitted to the scanned film in the examples. On the H3 render from Example 03, with no film connected, it gave 97-124% of the original film's moving grain across darks, mid-tones, and highlights. Its report shows the grain it added in **Film Grain Match**'s units. *(Example [07](#07-add-film-grain-to-a-generated-shot))*

<details>
<summary>Screenshot</summary>

<img src="docs/images/nodes_finish.webp" width="848" alt="Replacement Composite, Frame Patch, Detail Composite, Match Film Look, Match Film Optics, Match Motion Blur, Film Grain Match, and Film Grain in ComfyUI, with the reports from Examples 03 and 07">

</details>

### Output and upscaling

- **Working Resolution** (`FilmComp/Write`) decodes a file from Load Video at the chosen short edge and passes audio, fps and a file reference to Write Video. For source-size export, connect the restored images, original camera track and stabilized coverage. If you replace the ground, supply the ground mask and its switch too. *(Example 09)*
- **Write Video** (`FilmComp/Write`) uses PyAV and the FFmpeg libraries included with ComfyUI. No separate install is needed. For an element a colorist or compositor can work on, connect the matte (for example Restore Camera Move's mask) and choose ProRes 4444: the matte is written as straight, full-range alpha, and the sidecar JSON records it. At source size, alpha is 0 outside the coverage and its feathered edge, where the frame is the original plate. *(Used in every example)*
  - **Format**. Choose ProRes 422 HQ (10-bit MOV) for a master, H.264 (8-bit MP4) for review, lossless FFV1 (10-bit MKV) for archiving, or ProRes 4444 (10-bit MOV with alpha) for an element with its matte.
  - **Color and timing**. The writer converts 16-bit RGB with accurate rounding, applies BT.709 conversion and tags, and preserves exact frame rates such as `24000/1001`.
  - **Metadata**. A JSON sidecar saves the workflow prompt and seeds unless you start ComfyUI with `--disable-metadata`.
  - **Review copy**. Optionally write a browser-playable copy alongside the master.
- **Preview Video** (`FilmComp/Write`) plays frames inline inside the node from a quick H.264 in ComfyUI's temp folder, with an optional yellow mask overlay for inspecting mattes and intermediate steps. *(Used in every example)*
- **Topaz Video Upscale** (`FilmComp/Upscale`) upscales or interpolates a clip through Topaz Labs' Video API using your own API key from `TOPAZ_API_KEY` or `<ComfyUI user dir>/topaz_api_key.txt`. The key is never stored as a node widget, so it stays out of saved workflows.

<details>
<summary>Screenshot</summary>

<img src="docs/images/nodes_output.webp" width="822" alt="Working Resolution, Write Video, Preview Video, and Topaz Video Upscale in ComfyUI">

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

- Always add grain last. Running **Match Motion Blur** after grain smears the grain out.
- **Match Motion Blur** defaults to a `0.5` shutter, the blur of a 180-degree film shutter. On a test shot with a fast hand move near a face, `0.5` gave the hand a smear like the film's, and the face kept 99% of its fine detail. The optical flow measured the face's own movement to within half a pixel of a check that doesn't use flow, so it doesn't overstate motion there. At `0.2` the hand stayed nearly as crisp as the render. The default used to be `0.2` because `0.5` looked too soft, but that came from a bug fixed in [#62](https://github.com/bardisty/comfyui-filmcomp/pull/62): the blur used each pixel's motion from one frame earlier, so it smeared still areas a fast move had just left. If a fast move smears more than the film's, lower `shutter`.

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

GPL-3.0-or-later, the same license as ComfyUI. See [LICENSE](LICENSE). All example footage and sample photos are in the public domain.
