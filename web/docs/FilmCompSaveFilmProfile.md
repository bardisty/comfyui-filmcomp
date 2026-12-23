# Save Film Profile

Connect the profile, enter a name without a path or extension, and run. The node writes `output/filmcomp_profiles/<name>.json`. If the name is taken by different measurements, it adds a number. The `path` output gives the actual filename relative to the output directory.

## Inputs

- **profile** (FILM_PROFILE). From Analyze Film.
- **name** (STRING, default `film`). A filename without an extension or folder.

## Outputs

- **path** (STRING). The saved file, relative to the output folder.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
