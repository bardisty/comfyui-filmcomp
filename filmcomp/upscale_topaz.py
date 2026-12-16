"""Topaz Labs video enhancement with your own Topaz API key (api.topazlabs.com), not through Comfy's proxy.

Flow (developer.topazlabs.com Video API): POST /video/ -> PATCH /{id}/accept (upload URL) -> PUT the mp4 ->
PATCH /{id}/complete-upload -> GET /{id}/status until complete -> download.

Each model only receives the filter fields its page in Topaz's docs lists. The key is read from the TOPAZ_API_KEY
environment variable, else from <ComfyUI user dir>/topaz_api_key.txt; it is never a widget, so it never ends up in
saved workflows or in the metadata of saved files.
"""

import asyncio
import logging
import math
import os
import shutil
import tempfile
import time
from urllib.parse import urlsplit

import aiohttp

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import Input, InputImpl, Types, io, ui

API = "https://api.topazlabs.com/video"
KEY_ENV = "TOPAZ_API_KEY"
KEY_FILE = "topaz_api_key.txt"
POLL_SECONDS = 10
TIMEOUT_SECONDS = 3 * 3600
AST2_MAX_FRAMES, AST2_MAX_FRAMES_WITH_PROMPT = 9000, 450

# kind sets which parameters a model sends (see build_filters); plain models send none
GENERATIVE = [
    ("Starlight 2.7", "sl-2.7", "sharpness_int"),
    ("Starlight Precise 2.6", "slp-2.6", "sharpness"),
    ("Starlight Precise 2.5", "slp-2.5", "plain"),
    ("Starlight Fast 3", "slf-3", "plain"),
    ("Starlight Fast 2", "slf-2", "plain"),
    ("Astra 2 (creative)", "ast-2", "astra2"),
    ("Astra 1 / Starlight Creative (deprecated)", "slc-1", "astra1"),
]
PRECISION = [
    ("Proteus", "prob-4"),
    ("Proteus Natural (2x only)", "pnat-1"),
    ("Rhea (up to 4x)", "rhea-1"),
    ("Iris Medium Quality (faces)", "iris-2"),
    ("Iris Low Quality (faces)", "iris-3"),
    ("Artemis High Quality", "ahq-12"),
    ("Artemis Medium Quality", "amq-13"),
    ("Artemis Low Quality", "alq-13"),
    ("Gaia High Quality", "ghq-5"),
    ("Gaia CG", "gcg-5"),
    ("Theia Fine Tune Detail", "thd-3"),
    ("Theia Fine Tune Fidelity", "thf-4"),
]
MODEL_IDS = {name: mid for name, mid, _ in GENERATIVE} | {name: mid for name, mid in PRECISION}
MODEL_NAMES = {mid: name for name, mid in MODEL_IDS.items()}
MODEL_KIND = {name: kind for name, _, kind in GENERATIVE} | {name: "precision" for name, _ in PRECISION}
NO_UPSCALE = "None (interpolation only)"
# models whose docs cap the output size; Topaz rejects larger outputs only after the upload
MODEL_MAX_SIDE = {"sl-2.7": 4096}

# shared Precision tuning: (field, ui name, min, max, step, tooltip)
PRECISION_FIELDS = [
    ("details", "details", -1.0, 1.0, 0.01, "Detail reconstruction."),
    ("compression", "compression", -1.0, 1.0, 0.01, "Compression artifact recovery."),
    ("noise", "noise", -1.0, 1.0, 0.01, "Noise reduction."),
    ("halo", "halo", -1.0, 1.0, 0.01, "Halo reduction."),
    ("preblur", "preblur", -1.0, 1.0, 0.01, "Anti-aliasing and deblur strength."),
    ("blur", "sharpen", -1.0, 1.0, 0.01, "Sharpening (Topaz's 'blur' field)."),
    ("recoverOriginalDetailValue", "recover_original_detail", 0.0, 1.0, 0.01, "Reintroduces source detail."),
    ("grain", "grain", 0.0, 0.1, 0.001, "Grain added after processing."),
    ("grainSize", "grain_size", 0.0, 5.0, 0.1, "Grain size."),
]

INTERPOLATION = {"Apollo": "apo-8", "Apollo Fast": "apf-2", "Chronos": "chr-2", "Chronos Fast": "chf-3", "Aion": "aion-1"}
# measured against the live API: Starlight / Astra requests accept only these interpolation models
GENERATIVE_INTERPOLATION = {"apo-8", "chr-2"}
GENERATIVE_IDS = {mid for _, mid, _ in GENERATIVE}

# target short edge and the long-edge cap of the matching 16:9 frame; or a factor of the source size
RESOLUTIONS = {"4K (2160p)": (2160, 3840), "1440p": (1440, 2560), "1080p": (1080, 1920), "2x source": 2.0,
               "source size": 1.0}

# (videoEncoder, videoProfile, container)
ENCODERS = {
    "H265 10-bit": ("H265", "Main10", "mp4"),
    "H265 8-bit": ("H265", "Main", "mp4"),
    "H264": ("H264", "High", "mp4"),
    "ProRes 422 HQ (mov)": ("ProRes", "422 HQ", "mov"),
    "AV1 10-bit": ("AV1", "10-bit", "mp4"),
}
ENCODER_MAX_SIDE = {"H264": 4096}


def _model_options():
    sharp = lambda default, tip: io.Float.Input("sharpness", default=default, min=1.0, max=5.0, step=0.1, tooltip=tip)
    options = []
    for name, _, kind in GENERATIVE:
        if kind == "sharpness_int":
            inputs = [io.Int.Input("sharpness", default=4, min=1, max=5,
                                   tooltip="1 is softer and more natural, 5 is sharpest (the API default). 3 looks about "
                                           "like 1 on Precise 2.6, and 4 like its 3.")]
        elif kind == "sharpness":
            inputs = [sharp(3.0, "1.0 is softer and more natural, 5.0 is sharpest (the API default). Legacy model: "
                                 "Topaz replaced it with Starlight 2.7.")]
        elif kind == "astra2":
            inputs = [
                io.Float.Input("creativity", default=0.0, min=0.0, max=1.0, step=0.05, display_mode=io.NumberDisplay.slider,
                               tooltip="How far Astra 2 may reinvent detail. 0 stays closest to the source."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="Optional descriptive scene prompt. With a prompt Astra 2 takes at most %d frames."
                                        % AST2_MAX_FRAMES_WITH_PROMPT),
                io.Float.Input("sharp", default=0.5, min=0.0, max=1.0, step=0.01, display_mode=io.NumberDisplay.slider,
                               tooltip="Pre-enhance sharpness: 0 Gaussian blur, 0.5 passthrough, 1 unsharp-mask sharpening."),
            ]
        elif kind == "astra1":
            inputs = [io.Combo.Input("creativity", options=["low", "middle", "high"], default="low",
                                     tooltip="Creative strength. Deprecated model, retired on or after 2027-01-01.")]
        else:
            inputs = []
        options.append(io.DynamicCombo.Option(name, inputs))
    for name, _ in PRECISION:
        inputs = [io.Combo.Input("parameters", options=["Auto", "Relative", "Manual"], default="Auto",
                                 tooltip="Auto: Topaz estimates every setting (the sliders are ignored). Relative: your "
                                         "values nudge its estimates. Manual: your values are used as they are.")]
        inputs += [io.Float.Input(ui_name, default=0.0, min=lo, max=hi, step=step, tooltip=tip, advanced=True)
                   for _, ui_name, lo, hi, step, tip in PRECISION_FIELDS]
        options.append(io.DynamicCombo.Option(name, inputs))
    options.append(io.DynamicCombo.Option(NO_UPSCALE, []))
    return options


def _interpolation_options():
    options = [io.DynamicCombo.Option("off", [])]
    for name in INTERPOLATION:
        options.append(io.DynamicCombo.Option(name, [
            io.Float.Input("fps", default=48.0, min=15.0, max=240.0, step=1.0, tooltip="Output frame rate."),
            io.Int.Input("slowmo", default=1, min=1, max=16, advanced=True,
                         tooltip="Slow-motion factor: 2 makes the clip twice as long. Above 1 costs more."),
            io.Boolean.Input("remove_duplicates", default=False, advanced=True,
                             tooltip="Detect and replace duplicate frames in the source."),
            io.Float.Input("duplicate_threshold", default=0.01, min=0.001, max=0.1, step=0.001, advanced=True,
                           tooltip="How alike two frames must be to count as a duplicate that interpolation replaces. "
                                   "Lower catches only near-identical frames."),
        ]))
    return options


def build_filters(model, interpolation):
    """Widget values -> the Topaz filters list, sending only the fields each model's docs list."""
    filters = []
    name = model["model"]
    if name != NO_UPSCALE:
        flt = {"model": MODEL_IDS[name]}
        kind = MODEL_KIND[name]
        if kind == "sharpness_int":
            flt["sharpness"] = int(model["sharpness"])
        elif kind == "sharpness":
            flt["sharpness"] = round(float(model["sharpness"]), 2)
        elif kind == "astra2":
            flt.update(creativity=round(float(model["creativity"]), 3), sharp=round(float(model["sharp"]), 3))
            if (model.get("prompt") or "").strip():
                flt["prompt"] = model["prompt"].strip()
        elif kind == "astra1":
            flt.update(creativity=model["creativity"], isOptimizedMode=True)
        elif kind == "precision":
            flt["auto"] = model["parameters"]
            if model["parameters"] != "Auto":
                for field, ui_name, *_ in PRECISION_FIELDS:
                    flt[field] = round(float(model[ui_name]), 4)
        filters.append(flt)
    choice = interpolation["interpolation"]
    if (choice != "off" and filters and filters[0]["model"] in GENERATIVE_IDS
            and INTERPOLATION[choice] not in GENERATIVE_INTERPOLATION):
        raise ValueError("Topaz pairs %s only with Apollo or Chronos interpolation, not %s." % (name, choice))
    if choice != "off":
        flt = {"model": INTERPOLATION[choice], "fps": float(interpolation["fps"]), "slowmo": int(interpolation["slowmo"]),
               "duplicate": bool(interpolation["remove_duplicates"])}
        if flt["duplicate"]:
            flt["duplicateThreshold"] = float(interpolation["duplicate_threshold"])
        filters.append(flt)
    return filters


def target_size(width, height, resolution):
    spec = RESOLUTIONS[resolution]
    if isinstance(spec, float):
        w, h = width * spec, height * spec
    else:
        short, long_cap = spec
        ratio = width / height
        if width >= height:
            h, w = short, short * ratio
            if w > long_cap:
                w, h = long_cap, long_cap / ratio
        else:
            w, h = short, short / ratio
            if h > long_cap:
                h, w = long_cap, long_cap * ratio
    return int(round(w / 4)) * 4, int(round(h / 4)) * 4  # Topaz rounds output sizes to multiples of 4


def api_key():
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        path = os.path.join(folder_paths.get_user_directory(), KEY_FILE)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                key = f.read().strip()
    if not key:
        raise RuntimeError("No Topaz API key: set the %s environment variable (then restart ComfyUI) or put the key in %s"
                           % (KEY_ENV, os.path.join(folder_paths.get_user_directory(), KEY_FILE)))
    return key


async def _json(session, method, url, **kwargs):
    # A redirect is an error, not followed: on a redirect to another host aiohttp drops only the Authorization and
    # Cookie headers, so the session's X-API-Key would go to whatever host the redirect named.
    for attempt in range(6):
        async with session.request(method, url, allow_redirects=False, **kwargs) as r:
            if r.status == 429 and attempt < 5:  # rate limited: back off and retry
                await asyncio.sleep(2 ** attempt)
                continue
            if 300 <= r.status < 400:
                raise RuntimeError("Topaz %s %s answered with a redirect (%d); FilmComp doesn't follow redirects with "
                                   "your API key" % (method, url.replace(API, ""), r.status))
            text = await r.text()
            if r.status >= 400:
                raise RuntimeError("Topaz %s %s failed (%d): %s" % (method, url.replace(API, ""), r.status, text[:1500]))
            return await r.json(content_type=None) if text else {}


def _https(url, what):
    """The presigned upload or download URL Topaz handed back, refused unless it is https with a host. The URL itself is
    a short-lived credential, so errors leave it out."""
    parts = urlsplit(url) if isinstance(url, str) else None
    if parts is None or parts.scheme.lower() != "https" or not parts.hostname:
        raise RuntimeError("Topaz gave a %s URL that isn't https; FilmComp won't use it" % what)
    return url


def build_request(video_meta, filters, resolution, encoder, compression):
    src_w, src_h, fps, frames, size = video_meta
    num = lambda x: int(x) if float(x).is_integer() else float(x)
    fps = num(fps)
    for f in filters:
        if "fps" in f:
            f["fps"] = num(f["fps"])
    upscaling = filters[0]["model"] not in INTERPOLATION.values()
    out_w, out_h = target_size(src_w, src_h, resolution) if upscaling else (src_w, src_h)
    interp = next((f for f in filters if f["model"] in INTERPOLATION.values()), None)
    out_fps = interp["fps"] if interp else fps
    venc, vprof, container = ENCODERS[encoder]
    model_cap = MODEL_MAX_SIDE.get(filters[0]["model"])
    if model_cap and max(out_w, out_h) > model_cap:
        raise ValueError("%s outputs at most %d px per side; %dx%d is too large, so pick a smaller resolution"
                         % (MODEL_NAMES[filters[0]["model"]], model_cap, out_w, out_h))
    if max(out_w, out_h) > ENCODER_MAX_SIDE.get(venc, 8192):
        raise ValueError("%s output is limited to %d px per side; %dx%d needs H265, ProRes or AV1"
                         % (venc, ENCODER_MAX_SIDE.get(venc, 8192), out_w, out_h))
    output = {"resolution": {"width": out_w, "height": out_h}, "frameRate": out_fps, "audioCodec": "AAC",
              "audioTransfer": "Copy", "videoEncoder": venc, "videoProfile": vprof, "container": container}
    if venc != "ProRes":
        output["dynamicCompressionLevel"] = compression
    body = {"source": {"container": "mp4", "size": size, "duration": max(1, math.ceil(frames / fps)),
                       "frameCount": frames, "frameRate": fps, "resolution": {"width": src_w, "height": src_h}},
            "filters": filters, "output": output}
    return body, (out_w, out_h, out_fps, container)


class TopazVideoUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompTopazUpscale",
            display_name="FilmComp: Topaz Video Upscale (own API key)",
            search_aliases=["filmcomp", "upscale", "topaz", "super resolution", "starlight"],
            category="FilmComp/Upscale",
            description="Enhances a video with a Topaz model in Topaz's cloud, billed to your Topaz API account: Starlight "
                        "and Astra (generative), the Precision models (Proteus, Rhea, Iris, Artemis, Gaia, Theia) and "
                        "optional frame interpolation. The key comes from TOPAZ_API_KEY or <user dir>/topaz_api_key.txt. "
                        "Topaz's file is saved to the output folder as delivered, without re-encoding.",
            inputs=[
                io.Video.Input("video", tooltip="The shot to upscale, e.g. from Create Video."),
                io.DynamicCombo.Input("model", options=_model_options(),
                                      tooltip="Starlight / Astra: generative, best for AI video and heavy restoration, billed "
                                              "per output frame. Precision models: classic enhancement, much cheaper."),
                io.Combo.Input("resolution", options=list(RESOLUTIONS), default="4K (2160p)",
                               tooltip="Output size, aspect kept. 4K/1440p/1080p set the short edge (long edge capped at "
                                       "the 16:9 width). Ignored for interpolation only."),
                io.DynamicCombo.Input("interpolation", options=_interpolation_options(),
                                      tooltip="Optional frame interpolation after the upscale, e.g. 24 -> 48 or 60 fps. With a Starlight or Astra "
                                              "model only Apollo and Chronos are accepted."),
                io.Combo.Input("encoder", options=list(ENCODERS), default="H265 10-bit",
                               tooltip="Topaz's output encoding. H264 is limited to 4096 px per side."),
                io.Combo.Input("compression", options=["Low", "Mid", "High"], default="Low",
                               tooltip="dynamicCompressionLevel for H265/H264/AV1. Low = largest file, best quality."),
                io.String.Input("filename_prefix", default="video/topaz",
                                tooltip="Path under ComfyUI's output folder; a counter and the extension are added."),
                io.Int.Input("upload_crf", default=10, min=0, max=30, advanced=True,
                             tooltip="H.264 quality of the upload when the input video is not already an mp4 file "
                                     "(lower is better; 10 is visually lossless)."),
            ],
            outputs=[io.Video.Output(display_name="video"),
                     io.String.Output(display_name="report", tooltip="The node's report as text (it also shows on the node after a run).")],
            is_output_node=True,
        )

    @classmethod
    async def execute(cls, video: Input.Video, model, resolution, interpolation, encoder, compression, filename_prefix,
                      upload_crf=10) -> io.NodeOutput:
        filters = build_filters(model, interpolation)
        if not filters:
            raise ValueError("Nothing to do: choose a model or turn on interpolation.")
        src_w, src_h = video.get_dimensions()
        fps = float(video.get_frame_rate())
        frames = video.get_frame_count()
        if filters[0]["model"] == "ast-2":
            limit = AST2_MAX_FRAMES_WITH_PROMPT if "prompt" in filters[0] else AST2_MAX_FRAMES
            if frames > limit:
                raise ValueError("Astra 2%s takes at most %d frames; this video has %d."
                                 % (" with a prompt" if "prompt" in filters[0] else "", limit, frames))
        key = api_key()

        workdir = tempfile.mkdtemp(prefix="topaz_", dir=folder_paths.get_temp_directory())
        try:
            src_path = cls._upload_file(video, workdir, upload_crf)
            body, (out_w, out_h, out_fps, container) = build_request(
                (src_w, src_h, fps, frames, os.path.getsize(src_path)), filters, resolution, encoder, compression)
            headers = {"X-API-Key": key, "accept": "application/json"}
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=600)
            async with aiohttp.ClientSession(headers=headers, timeout=timeout, trust_env=True) as s:
                created = await _json(s, "POST", API + "/", json=body)
                rid = created["requestId"]
                logging.info("Topaz request %s: %dx%d@%g -> %dx%d@%g, %d frames, filters %s",
                             rid, src_w, src_h, fps, out_w, out_h, out_fps, frames, filters)
                accepted = await _json(s, "PATCH", "%s/%s/accept" % (API, rid))
                urls = accepted.get("urls") or []
                if len(urls) != 1:
                    raise RuntimeError("Topaz asked for a %d-part upload; only single-part uploads (files under 500 MB) "
                                       "are supported. Request %s" % (len(urls), rid))
                etag = await cls._put(urls[0], src_path)
                await _json(s, "PATCH", "%s/%s/complete-upload/" % (API, rid),
                            json={"uploadResults": [{"partNum": 1, "eTag": etag}]})
                status = await cls._poll(s, rid)
                out_path = os.path.join(workdir, "topaz." + container)
                await cls._download(status["download"]["url"], out_path)
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise

        full_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), out_w, out_h)
        filename = "%s_%05d_.%s" % (name, counter, container)
        final = os.path.join(full_dir, filename)
        shutil.move(out_path, final)
        shutil.rmtree(workdir, ignore_errors=True)
        cost = (status.get("estimates") or {}).get("cost")
        report = "\n".join([
            " + ".join("%s %s" % (f["model"], {k: v for k, v in f.items() if k != "model"} or "") for f in filters),
            "%dx%d @ %g fps -> %dx%d @ %g fps, %d source frames, %s" % (
                src_w, src_h, fps, out_w, out_h, out_fps, frames, encoder),
            "Topaz credit estimate: %s" % (cost if cost else "not reported"),
            "request %s" % rid,
            os.path.join(subfolder, filename),
        ])
        logging.info("Topaz: %s", report.replace("\n", " | "))
        result = ui.SavedResult(filename, subfolder, io.FolderType.output)
        return io.NodeOutput(InputImpl.VideoFromFile(final), report,
                             ui={**ui.PreviewVideo([result]).as_dict(), "text": (report,)})

    @staticmethod
    def _upload_file(video, workdir, crf):
        src = video.get_stream_source() if isinstance(video, InputImpl.VideoFromFile) else None
        if isinstance(src, str) and src.lower().endswith(".mp4") and os.path.isfile(src):
            return src
        path = os.path.join(workdir, "source.mp4")
        video.save_to(path, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, crf=crf)
        return path

    @staticmethod
    async def _put(url, path):
        _https(url, "upload")
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=1800)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as s:  # presigned URL: no API key here
            with open(path, "rb") as f:
                # not following a redirect keeps the video going only to the host Topaz named
                async with s.put(url, data=f, headers={"Content-Type": "video/mp4"}, allow_redirects=False) as r:
                    if 300 <= r.status < 400:
                        raise RuntimeError("Topaz upload answered with a redirect (%d); FilmComp doesn't follow it"
                                           % r.status)
                    if r.status >= 400:
                        raise RuntimeError("Topaz upload failed (%d): %s" % (r.status, (await r.text())[:500]))
                    etag = r.headers.get("ETag") or r.headers.get("etag")
        if not etag:
            raise RuntimeError("Topaz upload returned no ETag")
        return etag

    @staticmethod
    async def _poll(session, rid):
        pbar = comfy.utils.ProgressBar(100)
        start = time.monotonic()
        last = None
        while time.monotonic() - start < TIMEOUT_SECONDS:
            if comfy.model_management.processing_interrupted():
                raise comfy.model_management.InterruptProcessingException(
                    "Stopped waiting for Topaz request %s. It keeps running and is billed; cancel it in the "
                    "Topaz dashboard if needed." % rid)
            st = await _json(session, "GET", "%s/%s/status" % (API, rid))
            state = str(st.get("status", "")).lower()
            if state != last:
                logging.info("Topaz request %s: %s", rid, state)
                last = state
            progress = st.get("progress")
            if isinstance(progress, (int, float)):
                pbar.update_absolute(int(max(0, min(100, progress))))
            if state == "complete":
                return st
            if state in ("failed", "canceled", "cancelled"):
                raise RuntimeError("Topaz request %s %s: %s" % (rid, state, st.get("message") or st))
            await asyncio.sleep(POLL_SECONDS)
        raise TimeoutError("Topaz request %s did not finish within %d min; it may still complete and be billed."
                           % (rid, TIMEOUT_SECONDS // 60))

    @staticmethod
    async def _download(url, path):
        _https(url, "download")
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=1800)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as s:
            # nothing secret is sent, so a storage redirect is followed, but the file must still arrive over https
            async with s.get(url) as r:
                if r.status >= 400:
                    raise RuntimeError("Topaz download failed (%d)" % r.status)
                _https(str(r.url), "download")
                with open(path, "wb") as f:
                    async for chunk in r.content.iter_chunked(1 << 20):
                        f.write(chunk)


NODES = [TopazVideoUpscale]
