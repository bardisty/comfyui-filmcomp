# Load Film Profile

Choose a saved file. **Save Film Profile** adds new files to the list. To use a profile on another machine, copy the JSON into that machine's `output/filmcomp_profiles/` folder and refresh ComfyUI. Connect the loaded profile directly to **Apply Film Profile**, **Finish Shot**, or **Finish Video**.

## Inputs

- **filename** (COMBO). A profile that Save Film Profile wrote to output/filmcomp_profiles.

## Outputs

- **profile** (FILM_PROFILE). The film's measurements, for Apply Film Profile, Finish Shot, Finish Video or Check Shot.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
