# Match Film Optics

**Match Film Optics** (`FilmComp/Grade`) matches radial chromatic aberration, edge and color softness, bloom, and halation. Run it after **Match Film Look** and before grain. See the [optics recipe](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#match-film-optics).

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

- **images** (IMAGE). Generated or composited sRGB frames, at delivery framing.
- **strength** (FLOAT, default `1.0`). Mix with the original. Zero bypasses analysis and processing.
- **measurement** (COMBO, default `Automatic`). Automatic follows changes to the shot. Measure once fills the controls and switches to Manual after a successful measurement. Choose Manual to tune by eye.
- **red_shift** (FLOAT, default `0.0`). Red displacement at the corners in pixels. Positive is outward.
- **blue_shift** (FLOAT, default `0.0`). Blue displacement at the corners in pixels. Positive is outward.
- **chroma_softness** (FLOAT, default `0.0`). Extra color blur in pixels, preserving luminance. Zero is off.
- **bloom** (FLOAT, default `0.0`). Broad neutral highlight glow. Zero is off.
- **halation** (FLOAT, default `0.0`). Narrow warm highlight spill. Zero is off.
- **optical_softness** (FLOAT, default `0.0`). Extra blur across all channels in output pixels. Matches edge softness without sharpening.
- **film** (IMAGE, optional). Reference shot for auto settings. Use a single take.
- **mask** (MASK, optional). Output coverage. Include room for halos around the insert. Black preserves the input exactly. This mask does not affect detection.
- **measure_mask** (MASK, optional). When measuring, sample edges where this mask exceeds 0.5 on both inputs. Use a broad region around both subjects, one mask or one per frame. Use mask separately to limit the output.

## Outputs

- **images** (IMAGE). The shot with the film's optics.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
