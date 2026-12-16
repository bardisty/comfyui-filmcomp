import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import assume, given
from hypothesis import strategies as st

from filmcomp.upscale_topaz import (ENCODER_MAX_SIDE, ENCODERS, GENERATIVE, GENERATIVE_INTERPOLATION,
                                    INTERPOLATION, MODEL_IDS, MODEL_KIND, MODEL_MAX_SIDE, NO_UPSCALE, PRECISION_FIELDS,
                                    RESOLUTIONS, _https, _json, build_filters, build_request, target_size)

sizes = st.integers(64, 8192)
unit = st.floats(0, 1)


@given(sizes, sizes, st.sampled_from(sorted(RESOLUTIONS)))
def test_target_size_is_multiple_of_4_and_keeps_orientation(w, h, resolution):
    ow, oh = target_size(w, h, resolution)
    assert ow % 4 == 0 and oh % 4 == 0
    assert ow > 0 and oh > 0
    if w > h:
        assert ow >= oh
    elif h > w:
        assert oh >= ow


@given(sizes, sizes, st.sampled_from([r for r, s in RESOLUTIONS.items() if isinstance(s, tuple)]))
def test_preset_target_size_fits_the_preset(w, h, resolution):
    short, long_cap = RESOLUTIONS[resolution]
    ow, oh = target_size(w, h, resolution)
    assert min(ow, oh) <= short
    assert max(ow, oh) <= long_cap
    assert abs((ow / oh) / (w / h) - 1) <= 4 / min(ow, oh)


@given(sizes, sizes, st.sampled_from([r for r, s in RESOLUTIONS.items() if isinstance(s, float)]))
def test_factor_target_size_scales_the_source(w, h, resolution):
    f = RESOLUTIONS[resolution]
    ow, oh = target_size(w, h, resolution)
    assert abs(ow - w * f) <= 2 and abs(oh - h * f) <= 2


@st.composite
def model_widgets(draw):
    name = draw(st.sampled_from(sorted(MODEL_IDS) + [NO_UPSCALE]))
    w = {"model": name}
    kind = MODEL_KIND.get(name)
    if kind == "sharpness_int":
        w["sharpness"] = draw(st.integers(1, 5))
    elif kind == "sharpness":
        w["sharpness"] = draw(st.floats(1, 5))
    elif kind == "astra2":
        w.update(creativity=draw(unit), sharp=draw(unit), prompt=draw(st.sampled_from(["", "  ", "a rainy street"])))
    elif kind == "astra1":
        w["creativity"] = draw(st.sampled_from(["low", "middle", "high"]))
    elif kind == "precision":
        w["parameters"] = draw(st.sampled_from(["Auto", "Relative", "Manual"]))
        for _, ui_name, lo, hi, *_ in PRECISION_FIELDS:
            w[ui_name] = draw(st.floats(lo, hi))
    return w


@st.composite
def interpolation_widgets(draw):
    choice = draw(st.sampled_from(["off"] + sorted(INTERPOLATION)))
    if choice == "off":
        return {"interpolation": "off"}
    return {"interpolation": choice, "fps": draw(st.floats(15, 240)), "slowmo": draw(st.integers(1, 16)),
            "remove_duplicates": draw(st.booleans()), "duplicate_threshold": draw(st.floats(0.001, 0.1))}


ALLOWED = {
    "plain": {"model"},
    "sharpness_int": {"model", "sharpness"},
    "sharpness": {"model", "sharpness"},
    "astra2": {"model", "creativity", "sharp", "prompt"},
    "astra1": {"model", "creativity", "isOptimizedMode"},
    "precision": {"model", "auto"} | {field for field, *_ in PRECISION_FIELDS},
}


@given(model_widgets(), interpolation_widgets())
def test_filters_send_only_the_fields_each_model_takes(model, interp):
    generative = model["model"] in {name for name, *_ in GENERATIVE}
    pairs_badly = (generative and interp["interpolation"] != "off"
                   and INTERPOLATION[interp["interpolation"]] not in GENERATIVE_INTERPOLATION)
    if pairs_badly:
        with pytest.raises(ValueError, match="Apollo or Chronos"):
            build_filters(model, interp)
        return
    filters = build_filters(model, interp)
    upscale = model["model"] != NO_UPSCALE
    assert len(filters) == upscale + (interp["interpolation"] != "off")
    if upscale:
        flt = filters[0]
        kind = MODEL_KIND[model["model"]]
        assert flt["model"] == MODEL_IDS[model["model"]]
        assert set(flt) <= ALLOWED[kind]
        if kind == "precision" and model["parameters"] == "Auto":
            assert set(flt) == {"model", "auto"}
        if kind == "astra2":
            assert ("prompt" in flt) == bool(model["prompt"].strip())
        if kind == "sharpness_int":
            assert type(flt["sharpness"]) is int and 1 <= flt["sharpness"] <= 5
    if interp["interpolation"] != "off":
        flt = filters[-1]
        assert flt["model"] == INTERPOLATION[interp["interpolation"]]
        assert ("duplicateThreshold" in flt) == interp["remove_duplicates"]


@given(model_widgets(), interpolation_widgets(), sizes, sizes, st.sampled_from([23.976, 24.0, 25.0, 29.97, 30.0, 60.0]),
       st.integers(1, 20000), st.sampled_from(sorted(RESOLUTIONS)), st.sampled_from(sorted(ENCODERS)))
def test_request_describes_a_valid_job(model, interp, w, h, fps, frames, resolution, encoder):
    assume(model["model"] != NO_UPSCALE or interp["interpolation"] != "off")
    try:
        filters = build_filters(model, interp)
    except ValueError:
        assume(False)
    venc = ENCODERS[encoder][0]
    try:
        body, (out_w, out_h, out_fps, container) = build_request((w, h, fps, frames, 10 ** 6), filters, resolution,
                                                                 encoder, 0.5)
    except ValueError as e:
        model_cap = MODEL_MAX_SIDE.get(filters[0]["model"])
        if model_cap and "outputs at most" in str(e):
            assert "at most %d px" % model_cap in str(e)
        else:
            assert "limited to %d px" % ENCODER_MAX_SIDE.get(venc, 8192) in str(e)
        return
    src, out = body["source"], body["output"]
    assert max(out_w, out_h) <= min(ENCODER_MAX_SIDE.get(venc, 8192), MODEL_MAX_SIDE.get(filters[0]["model"], 8192))
    assert out["resolution"] == {"width": out_w, "height": out_h}
    assert src["duration"] >= 1 and src["duration"] * src["frameRate"] >= frames
    assert ("dynamicCompressionLevel" in out) == (venc != "ProRes")
    assert container == ENCODERS[encoder][2]
    if model["model"] == NO_UPSCALE:
        assert (out_w, out_h) == (w, h)
    if interp["interpolation"] == "off":
        assert out_fps == src["frameRate"]
    else:
        assert out_fps == filters[-1]["fps"]


async def _serve(handler):
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    return server


def test_api_calls_refuse_redirects_so_the_key_stays_with_topaz():
    async def run():
        seen = []

        async def elsewhere(request):
            seen.append(request.headers.get("X-API-Key"))
            return web.json_response({"requestId": "stolen"})

        async def api(request):
            if request.path.endswith("/ok"):
                return web.json_response({"requestId": "r1"})
            raise web.HTTPTemporaryRedirect(str(other.make_url("/collect")))

        other = await _serve(elsewhere)
        topaz = await _serve(api)
        try:
            async with aiohttp.ClientSession(headers={"X-API-Key": "secret"}) as s:
                assert await _json(s, "GET", str(topaz.make_url("/video/r1/ok"))) == {"requestId": "r1"}
                with pytest.raises(RuntimeError, match="redirect"):
                    await _json(s, "PATCH", str(topaz.make_url("/video/r1/accept")))
        finally:
            await topaz.close()
            await other.close()
        return seen

    assert asyncio.run(run()) == []  # the key never reached the other server


@pytest.mark.parametrize("url", ["http://bucket.example/upload?sig=1", "ftp://bucket.example/x", "", None,
                                 "https:///no-host"])
def test_transfer_urls_must_be_https(url):
    with pytest.raises(RuntimeError, match="https"):
        _https(url, "upload")
    assert _https("https://bucket.example/upload?sig=1", "upload") == "https://bucket.example/upload?sig=1"


def test_starlight_27_rejects_outputs_past_4096_px_before_upload():
    filters = build_filters({"model": "Starlight 2.7", "sharpness": 4}, {"interpolation": "off"})
    assert filters == [{"model": "sl-2.7", "sharpness": 4}]
    body, (w, h, *_) = build_request((1920, 1080, 24.0, 48, 10 ** 6), filters, "4K (2160p)", "H265 10-bit", "Low")
    assert (w, h) == (3840, 2160)
    with pytest.raises(ValueError, match="Starlight 2.7 outputs at most 4096 px"):
        build_request((3840, 2160, 24.0, 48, 10 ** 6), filters, "2x source", "H265 10-bit", "Low")
