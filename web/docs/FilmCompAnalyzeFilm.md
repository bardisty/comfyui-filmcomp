# Analyze Film

Connect a continuous shot to `film`. The `profile` output carries the reference measurements. Connect it to several **Apply Film Profile** or **Finish Shot** nodes to finish multiple shots in one workflow.

## Inputs

- **film** (IMAGE). One continuous film shot. Similar subject matter and lighting work best.
- **grain_mode** (COMBO, default `auto`). Auto measures moving grain in video and spatial grain on a still. Per frame includes frozen texture and may mistake fine picture detail for grain.

## Outputs

- **profile** (FILM_PROFILE). The film's measurements, for Apply Film Profile, Finish Shot, Finish Video, Check Shot or Save Film Profile.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
