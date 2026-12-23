# Write Video

**Write Video** uses the PyAV and FFmpeg libraries included with ComfyUI. It preserves rates such as `24000/1001`, applies BT.709 conversion and tags, and can save a review copy in the same pass as the master. The videos and the JSON sidecar carry the workflow with its prompts and seeds, so dropping any of them on the canvas opens it again. `embed_workflow` keeps it out of the videos, here and in **Finish Video**. The sidecar still has it, unless ComfyUI runs with `--disable-metadata`. If you cancel an export, its unfinished files are deleted.

## Inputs

- **images** (IMAGE). The finished frames, at full precision.
- **fps** (FLOAT). From Working Resolution or Get Video Components. If no node gives you the rate, add a Float node and type it. 23.976 is written as exactly 24000/1001.
- **filename_prefix** (STRING, default `video/shot`). Path under ComfyUI's output folder; a counter and the extension are added. For a dated folder, use %date:yyyy-MM-dd%/shot or %year%-%month%-%day%/shot.
- **format** (COMBO, default `ProRes 422 HQ, 10-bit (.mov, master)`). ProRes for a master to cut back into the film, H.264 to review (tuned to keep film grain), FFV1 to archive losslessly, ProRes 4444 for an element with the matte as its alpha.
- **review_copy** (BOOLEAN, on by default). Also write an H.264 copy (same tags) that previews in the browser.
- **audio** (AUDIO, optional). For a frame range, use audio from the same Working Resolution node as the images. All supplied audio samples are written, and the report warns when they outlast the picture.
- **source** (FILMCOMP_SOURCE, optional). From Working Resolution. Writes at the source file's size: the finished area goes over the original frames, read one at a time. Needs coverage.
- **track** (FILMCOMP_CAMERA_TRACK, optional). The camera track, when coverage is on its stabilized canvas. Leave it open when coverage lies on the frames themselves.
- **coverage** (MASK, optional). Everything the workflow changed, for writing at the source's size. The original film is kept outside it. On the stabilized canvas when track is connected, otherwise on the frames.
- **ground_mask** (MASK, optional). Optional stabilized ground replacement area.
- **replace_ground** (BOOLEAN, optional). Also write the area in ground_mask from the finished frames.
- **monochrome** (BOOLEAN, optional). Convert the source background to monochrome too.
- **matte** (MASK, optional). The element's matte, matching the images (Restore Camera Move's mask). Written as straight alpha by ProRes 4444; other formats have no alpha. The color at the element's soft edge is the finished composite, so it carries the plate behind the element. At source resolution, keep the matte inside the coverage: alpha is zero beyond it.
- **embed_workflow** (BOOLEAN, on by default). Store the workflow in the video, as Save Video does. Drop the file on ComfyUI's canvas to open it again. Turn this off for a file you send to someone else, because the workflow includes your prompts. The JSON file next to the video still has it.

## Outputs

- **path** (STRING). The written file, relative to the output folder.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
