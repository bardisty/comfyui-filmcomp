# Film Grain Match

Measures three grain sizes and RGB correlation, then adds moving grain to a region or the whole shot. Choose [Measure once](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#measurement-modes) to tune the gains by tone and grain size. See [03](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#03-finish-a-generated-shot).

**Film Grain Match** matches moving grain by default. Set `match` to `grain per frame` to count frozen texture too. That mode measures each frame on its own, so it needs about 160 pixels on the short side, and more when the film is resized down to the render's size (about 250 for 4 times). Below that the report warns that the picture's shading can look like grain.

## Measurement modes

**Match Film Optics** and **Film Grain Match** start in **Automatic**. Leave it on when trying different shots. The node reuses a successful measurement while the inputs and measured controls stay the same. To adjust the result by hand, switch to **Manual** first. [See both nodes in ComfyUI.](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#measurement-modes)

| Node | What the node measures | What triggers a new measurement in Automatic |
| --- | --- | --- |
| **Match Film Optics** | Six corrections for color shifts, softness, bloom, and halation | Changes to `images`, `film`, or `measure_mask`. Adjusting the output `mask` or `strength` only changes the blend. A strength of zero bypasses the node. |
| **Film Grain Match** | Strength, three brightness gains, three tone levels, and three grain size gains | Changes to `film`, `render`, `region`, or the grain settings, including `measure_ring`, `feather`, and `seed`. Keep the seed fixed for comparisons. |

**Measure once** switches to **Manual** after a successful measurement. **Measured** means the controls still match that result. **Adjusted** means a measured control has changed. In Manual, Optics can run with `film` disconnected. Grain Match still needs `film` to measure texture and generate grain on each frame.

**Inputs changed** appears in Manual after a run if the inputs differ from the last measurement. The report names the changed inputs. Keep the values to carry a look across shots, or reconnect the reference, click **Remeasure**, and press **Run**. After a successful measurement, the node returns to the mode you were using.

**Remeasure** requests one fresh measurement. If the node skips measurement or the attempt fails, the controls stay unchanged. Check the report and click **Remeasure** again to retry with the same inputs.

**Saved workflows.** Each node saves the measured values, relevant settings, and hashes of the footage and masks in `measurement_state`. No frames are stored there. If an older workflow had `auto_detect` on, it opens in **Measure once**. If it was off, it opens in **Manual**. Input warnings become available after the first successful measurement.

**API prompts.** The `auto_detect` input accepts the three mode names or the original booleans. A connected Boolean controls measurement on each run, so the button is disabled while connected. Set the Boolean to true to measure or false to use the current controls.

## Inputs

- **film** (IMAGE). With a region mask, this image supplies the background outside it. Use the composited plate here to preserve earlier repairs and shadows. For a full-frame insert, connect the original grain reference.
- **render** (IMAGE). The footage with the regenerated region pasted in (same size as film), e.g. from Paste Crop. Without a region, any size.
- **region** (MASK, optional). Where the render replaces the film (one frame or one per frame). The core (> 0.5) is where the render's grain is measured. Leave it unconnected for a full-frame insert: every render frame gets grain, measured on the whole film frames (connect the original shot as film, or any shot from the same film, of any length and size).
- **measurement** (COMBO, default `Automatic`). Automatic follows changes to the shot. Measure once fills the controls and switches to Manual after a successful measurement. Choose Manual to tune by eye.
- **feather** (FLOAT, default `10.0`). Softness of the region's edge, px.
- **strength** (FLOAT, default `1.0`). Overall strength of the added grain (1 = matched to the film).
- **dark_gain** (FLOAT, default `1.0`). Strength in dark areas (around dark_level).
- **mid_gain** (FLOAT, default `1.0`). Strength in mid-tones (around mid_level).
- **bright_gain** (FLOAT, default `1.0`). Strength in bright areas (around bright_level).
- **dark_level** (INT, default `85`). Brightness (0-255) where dark_gain applies.
- **mid_level** (INT, default `130`). Brightness where mid_gain applies.
- **bright_level** (INT, default `170`). Brightness where bright_gain applies.
- **fine** (FLOAT, default `1.0`). Strength of the finest grain (~1 px).
- **medium** (FLOAT, default `1.0`). Strength of medium grain (~2 px).
- **coarse** (FLOAT, default `1.0`). Strength of coarse grain (~4 px).
- **match** (COMBO, default `moving grain (frame to frame)`). moving grain: match what changes between frames (what you see as live grain). grain per frame: match the grain within each frame (counts frozen texture).
- **channel_link** (FLOAT, default `-1.0`). How strongly the grain is shared between R, G and B. -1 = measure it from the film (recommended); 0 = independent channels; 1 = colorless grain.
- **smoothing** (INT, default `5`). Frames the grain measurements are averaged over (steadier strength).
- **edge_grain** (BOOLEAN, on by default). Add grain back along the soft edge, where film and render grain partly cancel.
- **measure_ring** (INT, default `200`). The film's grain is measured in a ring this wide (px) around the region, by brightness. Widen it when the region is much darker or brighter than its surroundings, such as a dark sign against the sky.
- **seed** (INT, default `0`). Seed of the added grain.

## Outputs

- **composite** (IMAGE). The film with the render in the region, and matching grain.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
