# Match Film Look

**Match Film Look** (`FilmComp/Grade`) maps black levels and highlights to a reference shot with a smooth roll-off. Leave `soften` at `0` if **Match Film Optics** follows. Otherwise, `-1` automatically matches the film's ratio of fine to coarse detail. See [02](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#02-continue-a-film-shot-with-minimax-h3) and [03](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#03-finish-a-generated-shot).

**Match Film Look** applies `color_strength` after the tone curve. The default `0` leaves color alone. Raise it toward `1` to match the reference's color cast across eight brightness bands, and its saturation in each of six hues, from reds to magentas. For a hue present in only one clip, the node uses the overall saturation change and blends it into the neighboring hues. The report's `Color:` line shows the correction.

The cast comes from the colors that both clips show. A red wall or a blue sky can fill much more of one clip than of the other without being read as a cast. In a brightness band where one clip shows only the wall and the other only gray, the node can't tell the two apart and may still correct for it. Lower `color_strength` if that happens.

The node limits cast changes to about 15 codes per band and saturation scaling to 0.5–1.25×. It blends between shared tones and fades the correction outside the range both clips contain. Clipped whites stay neutral and luma stays fixed.

For black-and-white scans, `monochrome_print` applies a single tint sampled from the reference midtones while preserving graded luminance. It ignores `color_strength`.

## Inputs

- **images** (IMAGE). The generated shot.
- **film** (IMAGE). A reference shot from the film (the shot it replaces).
- **tone** (BOOLEAN, on by default). Map the black point and highlights to the film's (no clipped digital whites).
- **tone_strength** (FLOAT, default `1.0`). How far the tone mapping goes toward the film (1 = all the way).
- **soften** (FLOAT, default `0.0`). Blur (gaussian sigma, px). 0 = off, for Match Film Optics to soften after this node. -1 = auto: match the film's fine-to-coarse detail ratio. Use it when Match Film Optics doesn't follow.
- **monochrome_print** (BOOLEAN, off by default). For black-and-white scans only. Replace color with a single tint sampled from the reference midtones across the shot.
- **color_strength** (FLOAT, default `0.0`). How far the color cast in each tone and the saturation in each hue go toward the film's (1 = all the way, limited). 0 = off. Ignored with monochrome_print.

## Outputs

- **images** (IMAGE). The graded shot.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
