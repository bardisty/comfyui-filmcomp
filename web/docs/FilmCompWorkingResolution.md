# Working Resolution

Connect an untrimmed file directly from **Load Video**. Choose the range here so the images, audio, and source reference all start at the same point. [Try frames 50 through 61 in Example 11.](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#load-a-frame-range)

| Control | What it selects |
| --- | --- |
| `working_resolution` | Short edge of the loaded frames, and of a whole-shot export. Choose **source** to keep the clip's own size, for example to finish a 4K render. Check the RAM estimate first. |
| `start_frame` | First frame to include, counting from zero. The output batch always starts at frame 0. |
| `frame_count` | Number of frames to load. Set it to 0 to continue through the end. Leave both controls at 0 to load the whole file. |

If fewer frames remain than requested, the node loads the available frames and reports the shorter range. A start beyond the last frame stops the run.

**Before Run.** With **Load Video** connected directly, **Estimated image RAM** updates when you change the file, range, or size settings. The node reads the video header, and warns when a clip has an odd width or height, because the run would stop there. **About** means the frame count comes from duration and frame rate. If the length is unknown, set a positive `frame_count` to see an upper limit labeled **Up to**. The estimate is unavailable if you connect another node to the filename, size, or range controls.

The estimate covers this node's working images at 12 bytes per pixel per frame (three 32-bit color channels). **Available** shows system RAM available on the machine running ComfyUI. Click **↻** to refresh it. Leave space for audio, reference clips, cached results, and later nodes. The estimate excludes GPU workloads.

**RAM warning.** The decoder temporarily holds a 16-bit copy of the frames, adding up to 50% to the batch size. If the combined size reaches available RAM, the node suggests a lower resolution or a shorter batch. Each suggestion aims to keep the output images within half the available RAM. The node leaves your settings unchanged.

![A 1,200-frame batch at 1080p needs 27.81 GiB with 12.49 GiB available. Working Resolution suggests 480p or a frame count of 269.](https://raw.githubusercontent.com/bardisty/comfyui-filmcomp/main/docs/images/working_memory_warning.png)

**After Run.** The report replaces the estimate with the actual source range, image batch size, and export size. When the clip was scaled, it gives two sizes. Finishing the whole shot exports the working size, so raise `working_resolution` for a larger file. A repair with `source` and `coverage` connected to **Write Video** exports at the size of the original film. **Write Video** reports the size, frame count, frame rate, and length of the file it wrote.

**Alignment.** For a replacement, select the same moment and duration in the film and render. Apply the same cut to any animated masks loaded separately. For example, in [08b](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#08b-composite-with-saved-masks), use **Image From Batch** on the loaded mask images before separating the color channels. A single mask can still cover the whole selection. Downstream frame numbers, including **Compare Video**'s `start_frame`, count from the start of the selection.

**Sound.** Connect `audio` and `fps` from the selected clip to **Write Video**. A range includes only the corresponding audio samples. Write Video keeps all supplied samples, and warns when they outlast the picture because a later step shortened the batch. It also says when the film has sound and none was connected.

**Write Video** and **Finish Video** keep multichannel audio. They use the source speaker layout when available and supported by the codec. For audio without speaker labels, FilmComp uses FFmpeg's default layout for the channel count, such as 5.1 for six channels.

**Source-size export.** Enable `deliver_at_source_resolution` and connect `source` and `coverage` to **Write Video**. Both the master and review copy start at the selected source frame. The writer rereads larger originals one frame at a time and keeps the film outside the coverage mask. The report warns when that cuts off part of your edit and lists the frames. If `coverage` isn't connected, the run stops before the nodes that make the images. For a stabilized mask, connect the camera `track` too. Include the ground mask and its switch if you replaced the ground. See [Example 04](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#04-remove-a-person-and-their-cast-shadow) for the wiring without a track, and [Example 06](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#06-change-a-sign-in-a-moving-shot) with one.

## Variable frame rate

**Working Resolution** and **Finish Video** count from the beginning of the file in playback order. A late start can take longer to load. Skipped frames stay out of the image batch. Later passes use the recorded timestamps to find the same frames again.

If the rate varies, the report shows the average fps for the selection. FilmComp keeps every selected frame once and cuts audio from the first selected timestamp up to the next frame after the selection. The output spaces the frames evenly, so motion can shift relative to sound within the shot. For precise lip sync, convert to a constant frame rate before choosing the range. If timestamps are missing or out of order, the report warns that audio cuts use the file's stated rate.

## Inputs

- **video** (VIDEO). One untrimmed file from Load Video.
- **working_resolution** (COMBO, default `720p`). Short edge in pixels, and the size of a whole-shot export. Source keeps the clip's own size. The RAM estimate covers this node's image batch. Decoding and later nodes need additional memory.
- **prevent_upscaling** (BOOLEAN, on by default). Keep smaller clips at their original size.
- **deliver_at_source_resolution** (BOOLEAN, on by default). For repairs. With source and coverage connected, Write Video puts the finished area back on the full-size film. Whole-shot exports keep the working size.
- **start_frame** (INT, default `0`). First source frame to load, counting from 0. The output batch starts at 0.
- **frame_count** (INT, default `0`). Load this many frames and the matching audio. 0 loads through the end. Use a smaller count to reduce RAM usage.

## Outputs

- **images** (IMAGE). The selected frames at working size.
- **audio** (AUDIO). The sound of the same frames, for Write Video.
- **fps** (FLOAT). The clip's frame rate, for Write Video.
- **source** (FILMCOMP_SOURCE). Where the film is and which frames were read. Connect it to Write Video to export a repair at the film's size.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.
