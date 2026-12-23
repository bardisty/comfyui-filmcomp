# Finish Video

Connect an untrimmed file from **Load Video** to `video`. Use one continuous shot per run. The node finishes and writes the file directly, then returns its relative `path` and a text `report`. [Example 13](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#13-finish-a-video-in-chunks) includes both clips. For phone footage and screen recordings, check [variable frame rate](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#variable-frame-rate).

| Control | How to use it |
| --- | --- |
| `chunk_size` | Frames to process together. Start with 0 to choose from available system RAM. To reduce memory further, try 4, 2, or 1. |
| `start_frame`, `frame_count` | Select the total range to export. Frames count from zero. A count of 0 runs to the end. Leave both at 0 for the whole video. |
| `working_resolution` | Cap the short edge for processing and export. Smaller inputs keep their size. Choose **source** to keep the original dimensions on larger files. The exported width and height must both be even. |
| `reference`, `profile` | Connect a second **Load Video** or a film profile. The node samples the entire reference independently of the render range. A reference can have an odd width or height. With both inputs disconnected, the node can apply motion blur and stock grain. |
| `include_audio` | Keep the render's audio for the selected range. An untrimmed export keeps the original audio tail. |
| `format`, `review_copy` | Choose ProRes 422 HQ, H.264, or FFV1. Enable the review copy to write an H.264 preview alongside ProRes or FFV1. |

**What happens during Run.** The node counts frames, samples the shot to fit the enabled passes, then writes both files in one pass. It reports completed chunks and remaining frames. Counting and sampling take extra time. Keep the files available until the export finishes.

**Recovering a finished export.** If Windows briefly locks a file, **Finish Video** retries the move automatically. If a file still cannot move, the error gives the path to a `.filmcomp-...` folder and lists any files left in the output folder. Close any app holding the files open, then move the master, review copy, and JSON file together to a free location. You can use the finished files without running the workflow again.

The [Finish Shot controls](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md#finish-shot) work the same way here. Motion blur uses the adjacent frames across each join. Grain follows one seeded sequence for the selected range. Changing `chunk_size` keeps the same sample positions. Changing the range can change the measured look.

**Memory.** Automatic sizing allows up to a quarter of currently available system RAM, capped at 1 GiB, for the image windows. It chooses between 1 and 64 frames. Measurement samples, codecs, optical flow, and GPU work need additional memory. If a single frame still needs too much memory, lower `working_resolution`.

For masks, compositing, or further processing in the graph, use **Working Resolution** and **Finish Shot**. Only the operations inside **Finish Video** run in chunks.

## Inputs

- **video** (VIDEO). One render directly from Load Video. Variable rates are averaged over the selected frames.
- **reference** (VIDEO, optional). Optional second Load Video for the film look. Samples the whole reference. Leave empty when using a profile.
- **profile** (FILM_PROFILE, optional). From Analyze Film or Load Film Profile. Use instead of a reference video.
- **working_resolution** (COMBO, default `1080p`). Cap the short edge for processing and export. Never enlarges the video. Source keeps the original dimensions and needs more memory.
- **chunk_size** (INT, default `0`). Frames to finish together. 0 chooses a size from available system RAM. Lower this to use less RAM. Even 1 keeps motion continuous.
- **start_frame** (INT, default `0`). First render frame, counting from zero.
- **frame_count** (INT, default `0`). Total frames to export. 0 runs to the end.
- **strength** (FLOAT, default `1.0`). Blend the finished shot with the input. Zero bypasses every pass.
- **tone** (BOOLEAN, on by default). Match black and white points to the reference or profile.
- **color** (BOOLEAN, on by default). Match color cast and saturation at half strength.
- **optics** (BOOLEAN, on by default). Match softness and lens effects supported by the measurements. Already soft footage stays soft.
- **motion_blur** (BOOLEAN, on by default). Apply a 180-degree shutter to fast motion in the render. Requires at least three frames. Turn off for unrelated images.
- **grain** (BOOLEAN, on by default). Add missing grain after motion blur. Without a reference or profile, add the selected stock's grain.
- **stock** (COMBO, default `16 mm color, 1950s (measured)`). Uses the preset's gauge. Ignored with a reference or profile. Try 65 mm for subtle texture, pushed 35 mm for grain in shadows or Super 8 for a coarse home movie. Black-and-white presets add neutral grain and preserve the picture's color. Only the 1950s preset was measured from the example scans.
- **seed** (INT, default `0`). Seed for grain. Keep it fixed while comparing settings.
- **include_audio** (BOOLEAN, on by default). Keep audio from the selected render range.
- **filename_prefix** (STRING, default `video/finished`). Path under ComfyUI's output folder; a counter and the extension are added. For a dated folder, use %date:yyyy-MM-dd%/shot or %year%-%month%-%day%/shot.
- **format** (COMBO, default `ProRes 422 HQ, 10-bit (.mov, master)`). Master format, with BT.709 color tags.
- **review_copy** (BOOLEAN, on by default). Also encode an H.264 review in the same pass.
- **embed_workflow** (BOOLEAN, on by default). Store the workflow in the video, as Save Video does. Drop the file on ComfyUI's canvas to open it again. Turn this off for a file you send to someone else, because the workflow includes your prompts. The JSON file next to the video still has it.

## Outputs

- **path** (STRING). The written file, relative to the output folder.
- **report** (STRING). The node's report as text. It also shows on the node after a run.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
