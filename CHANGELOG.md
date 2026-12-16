# Changelog

What changed in each FilmComp release, newest first. Each release's [GitHub release page](https://github.com/bardisty/comfyui-filmcomp/releases) shows the same notes, with the list of merged pull requests under them. Releases before 0.6.0 are only on that page.

## 0.6.0: Write Video delivers elements with alpha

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
