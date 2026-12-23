# Match Motion Blur

**Match Motion Blur** (`FilmComp/Motion`) follows optical flow to blur fast movement like a film shutter while keeping still areas sharp. See [motion blur and grain tips](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#motion-blur-and-grain).

## Inputs

- **images** (IMAGE). The shot to blur.
- **mask** (MASK, optional). Only blur here (e.g. the new person or the comp's matte).
- **shutter** (FLOAT, default `0.5`). Share of a frame's motion the blur covers. A 180-degree film shutter is 0.5. On a fast hand move, 0.5 smeared the hand like film and the face kept 99% of its fine detail; 0.2 left the hand nearly as crisp as the render.
- **samples** (INT, default `9`). Samples along the motion path.
- **min_motion** (FLOAT, default `2.0`). Motion (px per frame) below which nothing is blurred; full blur from twice this (flow noise on still areas is about 1 px).

## Outputs

- **images** (IMAGE). The shot with motion blur.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
