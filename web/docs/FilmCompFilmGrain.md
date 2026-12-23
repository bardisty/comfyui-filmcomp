# Film Grain

Choose a `stock` and `gauge`. The GPU generates fresh grain for each frame, strongest in the midtones, without raising blacks or dulling whites. See [07](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#07-add-film-grain-to-a-generated-shot).

Both nodes live under `FilmComp/Grain` and report grain in the same units. On the H3 render, the `16 mm color, 1950s (measured)` preset produced 97–124% of the original film's moving grain across darks, midtones, and highlights without a connected reference.

## Film grain presets

[Compare the presets on frame 50 of the red convertible](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#choose-a-grain-preset) or open [Example 15](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#15-compare-grain-presets) to play any two together.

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

## Inputs

- **images** (IMAGE). The finished shot.
- **stock** (COMBO, default `16 mm color, 1950s (measured)`). Try 65 mm for subtle texture, pushed 35 mm for grain in shadows or Super 8 for a coarse home movie. Black-and-white presets add neutral grain and preserve the picture's color. Only the 1950s preset was measured from the example scans.
- **gauge** (COMBO, default `from stock`). Leave at 'from stock' to use the preset's gauge. Choosing a gauge here overrides the size in the stock name. Smaller film gives bigger, stronger grain.
- **strength** (FLOAT, default `1.0`). Overall strength of the grain (1 = the stock's).
- **size** (FLOAT, default `1.0`). Grain size relative to the stock's (strength stays about the same). Below 1 sharpens the grain, for example for a 4K master.
- **color** (FLOAT, default `1.0`). How much the grain differs between R, G and B. 0 = colorless grain, 1 = the stock's, 2 = twice as colorful. Color grain survives high-quality masters (ProRes, x264 crf 10) but little of it survives delivery encodes.
- **shadows** (FLOAT, default `1.0`). Strength toward black, relative to the stock's.
- **highlights** (FLOAT, default `1.0`). Strength toward white, relative to the stock's.
- **seed** (INT, default `0`). Seed of the grain. The same seed gives the same grain on the same kind of device.
- **mask** (MASK, optional). Where to add grain and how much (0-1; one frame or one per frame). Unconnected: the whole frame.

## Outputs

- **images** (IMAGE). The shot with grain.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
