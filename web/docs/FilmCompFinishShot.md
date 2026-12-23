# Finish Shot

Find **Finish Shot** under `FilmComp/Grade`. Connect one continuous sRGB shot to `images`. The output keeps its frame count, dimensions, and alpha. Try [Example 11](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#11-finish-a-shot-in-one-node) to compare the result with the original.

Choose one source for the look. Connecting both `reference` and `profile` raises an error.

- **Reference.** Connect a film clip or still to `reference`. Pick similar lighting and subject matter. The clips can differ in length and size. Only the enabled passes take measurements.
- **Profile.** Connect **Analyze Film** or **Load Film Profile** to `profile`. Finish Shot uses those measurements and fits the corrections to the new render.
- **Images alone.** Leave both inputs empty. Only motion blur and grain run. Choose a [stock](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#film-grain-presets) to add grain at the preset's usual gauge. This adds grain even if the render already has texture.

The switches run in the order below. Turn off any pass the render already has.

| Switch | What it does |
| --- | --- |
| `tone` | Matches black and white points while protecting the midtones. |
| `color` | Matches color cast and saturation at half strength. Turn this off to keep the render's palette. |
| `optics` | Adds missing softness and lens effects where both shots provide reliable measurements. It cannot sharpen a soft render. |
| `motion_blur` | Follows movement in the render with a 180-degree shutter, nine samples, and a 2 px per frame motion threshold. Skips shots shorter than three frames. Turn it off for batches of unrelated stills. |
| `grain` | With a reference or profile, adds only the missing grain after motion blur. A reference clip uses moving grain and a still uses spatial grain. With either input connected, the stock preset is ignored, even if the report says grain was skipped. |

**Strength and mask.** At `strength` 1 the full finish applies. At 0 the node passes the input through. Connect a single `mask` or one per frame. White applies the finish and black keeps the original. Measurements use the whole shot. The node blends the finished RGB once, so a gray edge at 50% and strength 0.6 applies 30% of the finish. Keep the advanced `seed` fixed when comparing changes.

Read `report` for measured changes and skipped effects. For control over individual matching strengths, use [Apply Film Profile](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#film-profiles). For a different shutter or film gauge, use [separate passes](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#finish-a-generated-shot).

## Inputs

- **images** (IMAGE). The render to finish. Use one continuous shot in display-referred RGB.
- **reference** (IMAGE, optional). A film clip or still to measure. It can differ in size and length. Leave this empty when using a profile.
- **profile** (FILM_PROFILE, optional). Reuse measurements from Analyze Film or Load Film Profile. Leave reference disconnected.
- **mask** (MASK, optional). White applies the finish, black keeps the input. Use a single mask or one per frame. Measurements use the whole shot.
- **strength** (FLOAT, default `1.0`). Blend the finished shot with the input. Zero bypasses every pass.
- **tone** (BOOLEAN, on by default). Match black and white points to the reference or profile.
- **color** (BOOLEAN, on by default). Match color cast and saturation at half strength.
- **optics** (BOOLEAN, on by default). Match softness and lens effects supported by the measurements. Already soft footage stays soft.
- **motion_blur** (BOOLEAN, on by default). Apply a 180-degree shutter to fast motion in the render. Requires at least three frames. Turn off for unrelated images.
- **grain** (BOOLEAN, on by default). Add missing grain after motion blur. Without a reference or profile, add the selected stock's grain.
- **stock** (COMBO, default `16 mm color, 1950s (measured)`). Uses the preset's gauge. Ignored with a reference or profile. Try 65 mm for subtle texture, pushed 35 mm for grain in shadows or Super 8 for a coarse home movie. Black-and-white presets add neutral grain and preserve the picture's color. Only the 1950s preset was measured from the example scans.
- **seed** (INT, default `0`). Seed for grain. Keep it fixed while comparing settings.

## Outputs

- **images** (IMAGE). The finished shot.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
