<p align="center"><img src="docs/images/icon.png" width="128" alt=""></p>

<h1 align="center">FilmComp</h1>

FilmComp is a set of ComfyUI nodes that make generated video hold up next to real film footage, whether that's a
replaced person, a regenerated region or a whole generated shot. They match the footage's color, grain, sharpness,
motion blur and edges, rebuild what was behind something you removed, and write masters that cut back into the film.
They work with any model.

![A 1959 film shot wiping to its traffic removed, and a generated continuation of another shot wiping from the raw render to the finished one](docs/images/before_after.webp)

The nodes' own reports on the public-domain examples below show what that means in numbers.

- An H3 render that continues a 1959 shot had 20-31% of the film's frame-to-frame grain. After Film Grain Match it
  had 92-109%.
- Match Film Look raised the render's black point to the film's and softened it by 1.9 px, until its balance of fine
  and coarse detail matched the film's.
- Passing cars were removed from a shot whose camera drifts by up to 77 px, and the result still moves with the camera.

![Moving grain by tone, as a share of the film's: the render and the result after Film Grain Match](docs/images/grain_by_tone.jpg)

## Install

FilmComp needs a current ComfyUI: it was tested on 0.47.4, and it uses the core SAM 3 nodes and ComfyUI's current node
API, which older versions don't have. Search for FilmComp in ComfyUI-Manager and install it, then restart ComfyUI. To
install it by hand, clone this repo into `ComfyUI/custom_nodes/` and run `pip install -r requirements.txt` with
ComfyUI's Python. FilmComp also needs `ffmpeg` on PATH for Write Video and Preview Video, and a SAM 3 checkpoint for
the mattes, such as
[`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors)
(1.7 GB) in `ComfyUI/models/checkpoints/`. The SAM 3 nodes are part of core ComfyUI, and the example workflows offer
to download the checkpoint if it's missing.

The Comfy Registry's automatic scan may flag a version of FilmComp, as it flags many packs. ComfyUI-Manager still
installs a flagged version when ComfyUI listens only on localhost, which is the default. If your ComfyUI listens on a
network address (for example `--listen 0.0.0.0`), add `filmcomp` to `nodepack-whitelist.list` next to
ComfyUI-Manager's `config.ini`, or install by hand.

## Examples

Each example is a complete workflow that runs on public-domain 16 mm film, and every step shows its result in a
Preview Video node, so you can watch what it does.

1. Open the workflow. ComfyUI's template browser lists the examples under **filmcomp** (**comfyui-filmcomp** if you
   cloned the repo), or you can download the `.json` below and drag it into ComfyUI. From the template browser the
   workflow opens zoomed out to fit, so zoom in on the group **01 READ** at the far left to start.
2. Download its clips (linked under each example, and in the workflow's first note) into `ComfyUI/input/`.
3. Run it. The times are on an RTX 5080.

| Example | Needs | Time |
|---|---|---|
| [01 Remove the traffic from a film shot](#01-remove-the-traffic-from-a-film-shot) | SAM 3 | 190 s |
| [02 Continue a film shot with MiniMax H3](#02-continue-a-film-shot-with-minimax-h3) | [MiniMax H3 models](#models) | 170 s |
| [03 Finish a generated shot](#03-finish-a-generated-shot) | FilmComp only | 70 s |
| [04 Remove two cyclists from a moving shot](#04-remove-two-cyclists-from-a-moving-shot) | SAM 3 | 85 s |
| [05 Replace a person](#05-replace-a-person) | [MiniMax H3 models](#models), SAM 3, four more packs | about 12 min |
| [06 Change a sign in a moving shot](#06-change-a-sign-in-a-moving-shot) | [MiniMax H3 models](#models), SAM 3, MiniMax H3 Pro, KJNodes | 330 s |

### Models

The workflows link every model they load, so ComfyUI offers to download any that are missing. These are the files, if
you'd rather fetch them yourself. Each goes in the folder under `ComfyUI/models/`.

| File | Folder | Size | Examples |
|---|---|---|---|
| [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) | `checkpoints` | 1.7 GB | 01, 04, 05, 06 |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 02 |
| [`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | `loras` | 2.0 GB | 02 |
| [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | `vae` | 0.6 GB | 02 |
| [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `text_encoders` | 15.7 GB | 02, 05, 06 |
| [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) | `vae` | 2.8 GB | 02, 05, 06 |
| [`minimax_h3_image_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 05, 06 |
| [`minimax_h3_image_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors) | `vae` | 1.2 GB | 05, 06 |
| [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 05, 06 |
| [`minimax_h3_ref2va_viggle_pruned_int8_convrot.safetensors`](https://huggingface.co/drbaph/Viggle-Animate-ComfyUI/resolve/main/diffusion_models/minimax_h3_ref2va_viggle_pruned_int8_convrot.safetensors) | `diffusion_models` | 21 GB | 05 |
| [`viggle_animate_dmd_lora.safetensors`](https://huggingface.co/drbaph/Viggle-Animate-ComfyUI/resolve/main/loras/viggle_animate_dmd_lora.safetensors) | `loras` | 3.8 GB | 05 |
| [`fixed_embed_fwd_anyframe.safetensors`](https://huggingface.co/drbaph/Viggle-Animate-ComfyUI/resolve/main/text_cond/fixed_embed_fwd_anyframe.safetensors) | `text_cond` | 4 MB | 05 |
| [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) | `latent_upscale_models` | 0.7 GB | 06 |

### 01 Remove the traffic from a film shot

![The 1959 shot with passing cars, next to the result with the traffic removed](docs/images/example_traffic.webp)

SAM 3 finds the passing cars, and Clean Static Area removes them on stabilized frames. Restore Camera Move and Film
Grain Match then put the camera drift and the film's grain back. No generative model is used.

- Workflow: [01_remove_traffic_from_a_film_shot.json](examples/01_remove_traffic_from_a_film_shot.json)
- Clip: [traffic.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/traffic.mp4)

This is the core of the workflow in ComfyUI, from the SAM 3 masks to Film Grain Match.

![Example 01's core nodes in ComfyUI: SAM 3 car masks, Track Camera, Stabilize, Clean Static Area, Restore Camera Move and Film Grain Match, wired together](docs/images/example_workflow.png)

### 02 Continue a film shot with MiniMax H3

![The end of the 1959 shot cutting into its continuation: the raw H3 render, and the same frames finished with FilmComp](docs/images/example_continue.webp)

H3 continues a shot from its last frame, and the finish matches the render to the film's look, motion blur and grain.
It needs the models from ComfyUI's H3 image-to-video template.

- Workflow: [02_continue_a_film_shot_with_h3.json](examples/02_continue_a_film_shot_with_h3.json)
- Clip: [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4)

### 03 Finish a generated shot

The same finish as example 02, run on example 02's render, which is included, so it needs only FilmComp.

- Workflow: [03_finish_a_generated_shot.json](examples/03_finish_a_generated_shot.json)
- Clips: [convertible.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible.mp4) and [convertible_h3_render.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/convertible_h3_render.mp4)

### 04 Remove two cyclists from a moving shot

![The 1950 pan along the Nyhavn quay with two cyclists, next to the same pan with the cyclists removed](docs/images/example_cyclists.webp)

The camera pans along a Copenhagen quay with two cyclists. Temporal Clean Plate fills them in with the quay, railing
and road from the frames before and after, following the pan. No generative model is used.

- Workflow: [04_remove_cyclists_from_a_moving_shot.json](examples/04_remove_cyclists_from_a_moving_shot.json)
- Clip: [nyhavn_cyclists.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/nyhavn_cyclists.mp4)

### 05 Replace a person

![The 1950 carriage ride with the young man, next to the result with an older man in his place](docs/images/example_replace.webp)

An older man takes a young man's seat on a carriage ride through Paris. H3-Image repaints one frame, Viggle-Animate
renders him into the shot, and Replacement Composite keeps the woman beside him and the street as real film. A ref2va
pass refines his face. It follows the [Replace a person](#replace-a-person) recipe.

To put someone from a photo in his place instead, turn on **Use a photo of the new person** in group 02 and load the
photo. H3-Image puts the man from the photo into the frame, clothes and all, in the shot's light, focus and grain,
and the face pass takes the photo as a reference too. The photo prompts work for any clear photo of a man, so you only
swap the photo. The example photo is a 1943 Kodachrome of a garage mechanic.

It needs the MiniMax H3 models, the SAM 3 checkpoint, the [ComfyUI-Viggle-Animate-H3](https://github.com/Saganaki22/ComfyUI-Viggle-Animate-H3)
pack, two of my other packs, [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) and
[Photo Finish](https://github.com/bardisty/comfyui-photo-finish), and
[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) for the Set and Get nodes that carry links across the
workflow. The Viggle render takes 5 of its 12 minutes.

- Workflow: [05_replace_a_person.json](examples/05_replace_a_person.json)
- Clip: [paris_carriage.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/paris_carriage.mp4)
- Photo, for the photo mode: [garage_mechanic.jpg](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/garage_mechanic.jpg)

### 06 Change a sign in a moving shot

![The 1959 freeway sign reading Pasadena and Harbor Freeway, next to the result reading Hollywood and Ventura Freeway](docs/images/example_sign.webp)

The camera drifts under an overhead freeway sign, and the workflow changes it to read Hollywood Freeway and Ventura
Freeway. It follows the
[Regenerate a region when the camera moves](#regenerate-a-region-when-the-camera-moves) recipe, with
MiniMax H3 Pro's Region Hi-Res Latent for the hi-res pass. It needs the MiniMax H3 models, the SAM 3 checkpoint,
[MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) and
[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) for its Set and Get nodes.

- Workflow: [06_change_a_sign_in_a_moving_shot.json](examples/06_change_a_sign_in_a_moving_shot.json)
- Clip: [freeway_sign.mp4](https://github.com/bardisty/comfyui-filmcomp/raw/main/examples/media/freeway_sign.mp4)

### The footage

Examples 01, 02, 03 and 06 use [*Freeway Driving*](https://archive.org/details/202248_Freeway_Driving) (Fass-Levy
Films, 1959), and 04 and 05 use [*Europe at Your Window*](https://archive.org/details/202272_Europe_At_Your_Window)
(Kenneth Richter for Linjebuss, 1950). Both are public-domain films from the Prelinger Archives. The photo in example
05 is [*Garage mechanic near Newark, N.J.*](https://www.loc.gov/pictures/item/2017878857/) (Marjory Collins for the
Office of War Information, 1943), from the Library of Congress's public-domain FSA/OWI color photographs.

## Recipes

Each node does one job, and the order matters more than any single setting. (core) marks nodes from core ComfyUI.

### Replace a person

1. Track the original person with **SAM3 Video Track** (core), for example as "man", and the new person in the
   render as "person". **Pick Tracked Person** picks the right one by overlap; everyone else stays real film.
2. **Replacement Composite** puts the render on the footage. Give it both mattes, any props that the original person
   held, and the other people as the exclude mask. Set its grain to 0, since grain goes on once at the end.
3. To refine the face, crop the new head with **Person Crop**, build a **Detail Strength Mask** (for example only
   the eyes and glasses), and refine the crop at low denoise (0.4 worked). **Paste Crop** puts the whole crop back
   and returns that mask in frame space; blend with it in **Image Composite Masked** (core) so only the refined part
   changes.
4. **Match Motion Blur**, then **Film Grain Match**, both on the composite's matte.
5. **Write Video**.

[Example 05](#05-replace-a-person) follows these steps, with H3-Image and Viggle-Animate making the render.

### Regenerate a region when the camera moves

![Example 01 step by step: stabilized canvas, SAM 3 car masks, Clean Static Area, and the restored, grained result](docs/images/recipe_region.jpg)

1. **Track Camera** with the region masked out, then **Stabilize** with margins, so the region stands still and no
   frame loses its edges.
2. **Clean Static Area** rebuilds anything solid behind what you remove, such as a parked car, using per-frame SAM 3
   masks.
3. Subtract the cleaned area from the region (**MaskComposite**, core), so the model only redraws what is still
   missing.
4. **Crop a Fixed Box**, run your model, and put the result back with **Paste Crop**.
5. **Restore Camera Move** with the same track, so the new material moves with the film.
6. **Match Motion Blur**, **Film Grain Match** and **Write Video**.

The picture shows [example 01](#01-remove-the-traffic-from-a-film-shot), which skips steps 3 and 4 because it only
removes things. [Example 06](#06-change-a-sign-in-a-moving-shot) skips steps 2 and 3 instead, because nothing covers
the sign, and runs H3 twice in step 4: a preview at half size, then a hi-res pass with MiniMax H3 Pro's Region Hi-Res
Latent. It also leaves out Film Grain Match, because the hi-res pass refines the real footage at denoise 0.4 and keeps
the film's grain.

### Finish a generated shot

![Example 03: the raw H3 render and the same frame after Match Film Look, Match Motion Blur and Film Grain Match](docs/images/recipe_insert.jpg)

Upscale to the film's size with RTX Video Super Resolution (Comfy-Org's
[ComfyUI Nvidia VFX Nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes)) or **Topaz Video Upscale**. Then
run **Match Film Look**, **Match Motion Blur** and **Film Grain Match**, with the replaced shot as the film and no
region, and **Write Video**.

## Nodes

Nodes that measure something show a report on the node after each run: the camera path, crop sizes, how much of a
clean plate came from other frames, the grain by tone, and warnings such as a camera move that a locked-off clean plate
can't handle. Track Camera, Match Film Look, Match Motion Blur, Film Grain Match and Topaz Video Upscale also have a
`report` output.

**Camera** (`FilmComp/Camera`)
- **Track Camera** measures how each frame sits against a reference frame, using features outside an exclude mask.
  It refines every frame against the reference, so errors don't add up over the shot.
  Examples: [01](#01-remove-the-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot).
- **Stabilize** warps the frames and a mask onto the reference so the camera holds still, on a canvas with margins
  so that no frame loses its edges.
  Examples: [01](#01-remove-the-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot).
- **Restore Camera Move** puts the move back with the same track.
  Examples: [01](#01-remove-the-traffic-from-a-film-shot), [06](#06-change-a-sign-in-a-moving-shot).

  ![A stabilized shot: the picture holds still while the film frame's outline moves around the canvas](docs/images/stabilize.webp)

**Plate** (`FilmComp/Plate`)
- **Temporal Clean Plate** rebuilds the background behind a person from other frames.
  Example: [04](#04-remove-two-cyclists-from-a-moving-shot).
- **Clean Static Area** removes what moves across something that holds still. Each pixel becomes its median over the
  frames where nothing covers it, and pixels that are never clear can be filled from their neighbors. On a stabilized
  canvas, connect the track so that each frame only counts inside its own picture.
  Example: [01](#01-remove-the-traffic-from-a-film-shot).

  ![Clean Static Area on example 01: SAM 3 masks the cars, then the median over more and more frames clears the road](docs/images/clean_plate.webp)

**Crop** (`FilmComp/Crop`)
- **Person Crop** follows a tracked person and scales the crop to a model's canvas and frame grid.
  Example: [05](#05-replace-a-person).
- **Crop a Fixed Box** crops a fixed box and its region mask the same way.
  Example: [06](#06-change-a-sign-in-a-moving-shot).
- **Crop With Box** crops other images with the same box.
  Example: [05](#05-replace-a-person).
- **Inpaint Crop** crops around a person for a video inpainting model.
- **Paste Crop** scales a crop back into its box in the frames. It pastes the whole box, and returns a crop-space
  mask in frame space to blend the paste with.
  Examples: [05](#05-replace-a-person), [06](#06-change-a-sign-in-a-moving-shot).

**Matte** (`FilmComp/Matte`)
- **Pick Tracked Person** picks one object from a SAM 3 track by its overlap with a reference mask.
  Example: [05](#05-replace-a-person).
- **Detail Strength Mask** builds a strength map for a refine pass, such as the head at full strength with the mouth
  lighter, or only the band across the eyes.
  Example: [05](#05-replace-a-person).
- **Mask Present** checks whether a mask covers anything large enough to refine in at least `min_frames` frames, so an
  If/Else Switch can skip a person or head pass quietly when the shot has nobody.

**Composite** (`FilmComp/Composite`)
- **Replacement Composite** puts a re-rendered person or frame onto the footage. It matches color, tone, sharpness and
  black level, snaps the matte to the new person's edges, and fills the gaps that the original person leaves from
  neighboring frames. The matte can follow the person, cover the whole shot, or take the full frame.
  Example: [05](#05-replace-a-person).

**Grade** (`FilmComp/Grade`)
- **Match Film Look** maps a generated shot's black point and highlights to the film's, then softens it until its
  balance of fine and coarse detail matches.
  Examples: [02](#02-continue-a-film-shot-with-minimax-h3), [03](#03-finish-a-generated-shot).

**Motion** (`FilmComp/Motion`)
- **Match Motion Blur** smears fast movement along its optical flow, the way a film shutter does, and leaves still
  areas sharp.
  Examples: [02](#02-continue-a-film-shot-with-minimax-h3), [03](#03-finish-a-generated-shot),
  [05](#05-replace-a-person).

**Grain** (`FilmComp/Grain`)
- **Film Grain Match** gives a region, or a whole shot, the film's grain. Generated video barely changes its fine
  texture between frames, so the node matches the grain that moves from frame to frame, in three sizes and with the
  film's color correlation. With auto_detect on, it measures the film first and writes the gains into the node, and
  its report compares the film with the result tone by tone.
  Examples: [01](#01-remove-the-traffic-from-a-film-shot), [02](#02-continue-a-film-shot-with-minimax-h3),
  [03](#03-finish-a-generated-shot), [05](#05-replace-a-person).

**Write** (`FilmComp/Write`)
- **Write Video** takes 16-bit frames, converts them with an explicit BT.709 matrix, tags them BT.709 and keeps the
  exact frame rate (24000/1001). It writes ProRes 422 HQ 10-bit, H.264 or FFV1, with a sidecar JSON of the prompt
  and its seeds.
  Used in every example.
- **Preview Video** plays frames in the node, with an optional mask tinted yellow over them, from a quick H.264 in
  ComfyUI's temp folder. Use it to check the steps in between.
  Used in every example.

**Upscale** (`FilmComp/Upscale`)
- **Topaz Video Upscale** sends a shot through Topaz's upscaling API with your own key, which it reads from
  `TOPAZ_API_KEY` or `<ComfyUI user dir>/topaz_api_key.txt`.

## Tips

- Film weaves in the gate, so a fixed "whole shot" matte can show its edge against it. If it does, use "full frame".
- Keep Stabilize's margins on. Without them, the frame edges come back as streaks after Restore Camera Move.
- Where something always covers part of Clean Static Area's area, set `min_frames` low and turn on `fill_unseen`.
  Keep `percentile` at 50, because lower values pick up the colors of whatever passed in front.
- Film Grain Match's auto_detect writes its values into the node and turns itself off. Start from those values and
  tune by eye on the encoded video.
- Film Grain Match measures the film's grain by brightness, in a ring around the region. If the region is much darker
  or brighter than everything near it, such as a dark sign against the sky, widen `measure_ring` until the report
  compares the region's tones.
- Match Motion Blur defaults to a 0.2 shutter. A 180-degree shutter is 0.5, but optical flow overstates motion where
  hands cross a face, and 0.5 made a face too soft.
- Add grain once, last. Motion blur smears any grain added before it.
- When someone who looks like the person you replace walks behind them, track the original person with `max_objects`
  1. Otherwise the passer-by is replaced too wherever they touch the person's outline.
- Temporal Clean Plate's exclude mask keeps other people out of the fill, but if they stand where the removed person
  passes, nothing can fill those pixels. Leave it empty when they are far enough back to look like background.

## Video I/O

ComfyUI's own Save Video node truncates to 8 bit before converting, writes 4:2:0 and tags sRGB at 2997/125 fps, which is
fine for previews. If you write frames with ffmpeg yourself, convert with
`scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+bitexact` and tag the output BT.709,
because ffmpeg's defaults round down and write untagged BT.601. For grainy footage use libx264 at crf 8-10; in tests,
NVENC kept only 80-96% of the grain that moves from frame to frame.

## License

GPL-3.0-or-later, the same license as ComfyUI. See [LICENSE](LICENSE). The example footage is in the public domain.
