# Apply Film Profile

Connect the new frames to `images` and a `FILM_PROFILE` to `profile`. The output keeps the input dimensions, frame count and alpha. The report describes the corrections for this shot.

## Inputs

- **images** (IMAGE). The shot to finish, in display-referred RGB.
- **profile** (FILM_PROFILE). From Analyze Film or Load Film Profile.
- **strength** (FLOAT, default `1.0`). Overall output mix.
- **tone_strength** (FLOAT, default `1.0`). Match the film's contrast, black level and highlights. Zero keeps the shot's tone.
- **color_strength** (FLOAT, default `0.5`). Match cast and saturation. Set to zero to keep the shot's colors.
- **optics_strength** (FLOAT, default `1.0`). Add the softness, color shifts, bloom and halation that the shot lacks. Zero skips them.
- **grain_strength** (FLOAT, default `1.0`). Scale the added grain. Use zero if a separate grain pass follows.
- **seed** (INT, default `0`). Seed for the new grain. Keep it fixed when comparing adjustments.
- **mask** (MASK, optional). Blend the result over the input. White applies the profile, black preserves the input. Measurements always use the whole shot.

## Outputs

- **images** (IMAGE). The shot with the film's look.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
