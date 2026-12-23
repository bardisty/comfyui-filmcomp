"""Write Video's encoding: every format keeps the frame count, the exact rate, the BT.709 tags and all of the audio,
and the conversion keeps 16-bit precision."""
import json
import re
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from filmcomp import proxy, write
from filmcomp.write import FORMATS, _write

N, H, W = 12, 64, 96
RATE = "24000/1001"
SR = 48000
ELEMENT = "ProRes 4444, 10-bit + alpha (.mov, element)"
# The ProRes decoder hands 4:4:4 back as 12 bits, whatever the encoder was given
DECODED = {("prores_ks", "yuv444p10le"): "yuv444p12le", ("prores_ks", "yuva444p10le"): "yuva444p12le"}


def _audio(samples, channels=2):
    t = torch.arange(samples) / SR
    wave = torch.stack([0.5 * torch.sin(2 * torch.pi * 440 * (c + 1) * t) for c in range(channels)])
    return {"sample_rate": SR, "waveform": wave[None]}


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_every_format_keeps_frames_rate_tags_and_audio(tmp_path, decoded_lengths, fmt):
    spec = FORMATS[fmt]
    path = str(tmp_path / ("shot." + spec["ext"]))
    samples = int(SR * N * Fraction(RATE) ** -1) - 700        # the audio ends a little before the video
    _write(path, torch.rand(N, H, W, 3), RATE, fmt, _audio(samples))
    with av.open(path) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        assert v.codec_context.codec.id == av.Codec(spec["codec"], "w").id and v.codec_context.pix_fmt == DECODED.get(
            (spec["codec"], spec["pix"]), spec["pix"])
        assert v.average_rate == Fraction(RATE)
        frames = list(c.decode(v))
        f = frames[0]
        assert (f.color_range, f.colorspace, f.color_primaries, f.color_trc) == (1, 1, 1, 1)   # tv, bt709 x3
        c.seek(0)
        got = sum(fr.samples for fr in c.decode(a))
    assert len(frames) == N
    assert a.codec_context.name == spec["audio"][0] and a.codec_context.channels == 2
    assert got in decoded_lengths(samples, a.codec_context.name)


@pytest.mark.parametrize("layout", ["quad", "5.1(side)", "7.1", "hexadecagonal"])
def test_working_resolution_preserves_speaker_positions_and_samples(tmp_path, layout):
    fmt = next(iter(FORMATS))
    images = torch.rand(4, H, W, 3)
    audio = _audio(6000, len(av.AudioLayout(layout).channels))
    source, result = str(tmp_path / "source.mov"), str(tmp_path / "result.mov")
    _write(source, images, RATE, fmt, dict(audio, channel_layout=layout))
    _, decoded, *_ = proxy._decode(source, H, True, False)
    assert decoded["channel_layout"] == layout
    assert decoded["waveform"].is_contiguous()   # other nodes may call view()
    _write(result, images, RATE, fmt, decoded)
    with av.open(result) as c:
        frames = list(c.decode(audio=0))
        assert frames[0].layout.name == layout
        pcm = np.concatenate([f.to_ndarray() for f in frames], axis=1)
    expected = (decoded["waveform"][0].T * 32767).round().short().numpy()
    np.testing.assert_array_equal(pcm.reshape(expected.shape), expected)


def test_layout_must_match_waveform_before_encoding(tmp_path):
    with pytest.raises(ValueError, match="5.1.*2-channel"):
        _write(str(tmp_path / "bad.mov"), torch.rand(2, H, W, 3), RATE, next(iter(FORMATS)),
               dict(_audio(1024), channel_layout="5.1"))
    assert not list(tmp_path.iterdir())


def _ffv1_planes(path, images, frames=None):
    """Write images as FFV1 and read back the Y, U and V planes: of the first frame, or stacked over frames."""
    _write(path, images, RATE, "FFV1 10-bit, lossless (.mkv, archive)")
    with av.open(path) as c:
        decoded = list(c.decode(video=0))
    planes = [[np.frombuffer(bytes(p), "<u2").reshape(f.height, -1)[:, :f.width] for p in f.planes] for f in decoded]
    return planes[0] if frames is None else [np.stack([fp[i] for fp in planes]) for i in range(3)]


def test_conversion_keeps_more_than_8_bits(tmp_path):
    """A 16-bit ramp lands on nearly every 10-bit luma code; an 8-bit path would use about a quarter of them."""
    ramp = torch.linspace(0, 1, 1024).view(1, 1, 1024, 1).expand(1, 2, 1024, 3).contiguous()
    y = _ffv1_planes(str(tmp_path / "ramp.mkv"), ramp)[0][0]
    assert len(np.unique(y)) > 850


def test_decoded_frames_come_back_on_their_codes(tmp_path):
    """Untouched pixels must survive the trip through ComfyUI. ComfyUI decodes video with swscale to float RGB
    (gbrpf32le), and Write Video's conversion is its exact inverse, so writing the decoded frames again lands every
    pixel on the code it came from. A textbook BT.709 matrix would not: swscale's 16-bit RGB scale is about 256/255 off
    it, and on a real 8-bit plate the textbook matrix left only about half the luma on its code."""
    rng = np.random.default_rng(0)
    first = str(tmp_path / "plate.mkv")
    _write(first, torch.from_numpy(rng.uniform(0.05, 0.95, (3, H, W, 3)).astype(np.float32)), RATE,
           "FFV1 10-bit, lossless (.mkv, archive)")
    with av.open(first) as c:
        frames = list(c.decode(video=0))
    rgb = np.stack([f.to_ndarray(format="gbrpf32le") for f in frames])    # as ComfyUI's video loader decodes
    planes = [np.stack([np.frombuffer(bytes(f.planes[i]), "<u2").reshape(f.height, -1)[:, :f.width] for f in frames])
              for i in range(3)]
    again = _ffv1_planes(str(tmp_path / "again.mkv"), torch.from_numpy(rgb), frames=len(frames))
    for want, got in zip(planes, again):
        assert np.array_equal(want, got)


def test_odd_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="even width and height"):
        _write(str(tmp_path / "odd.mov"), torch.rand(2, 63, 96, 3), RATE, next(iter(FORMATS)))


def test_encoder_errors_name_the_node(tmp_path):
    with pytest.raises(RuntimeError, match="Write Video: couldn't write"):
        _write(str(tmp_path / "missing" / "shot.mov"), torch.rand(2, H, W, 3), RATE, next(iter(FORMATS)))


@pytest.mark.parametrize("failed", ["master.mov", "review.mp4"])
def test_dual_encoder_names_the_file_that_failed(tmp_path, failed):
    def path(name):
        return str((tmp_path / "missing" if name == failed else tmp_path) / name)

    frames = [np.zeros((N, H, W, 3), dtype="<u2")]
    with pytest.raises(RuntimeError, match=f"Finish Video: couldn't write {re.escape(failed)}:"):
        write._encode("Finish Video", path("master.mov"), frames, W, H, RATE, next(iter(FORMATS.values())),
                      review=path("review.mp4"))


def test_preview_requests_only_connected_inputs_when_enabled(monkeypatch):
    from filmcomp import write

    preview = write.PreviewVideo
    assert preview.check_lazy_status(images=None) == ["images"]
    assert preview.check_lazy_status(enabled=True, images=None, mask=None) == ["images", "mask"]
    assert preview.check_lazy_status(enabled=True, images=object(), mask=None) == ["mask"]
    assert preview.check_lazy_status(enabled=False, images=None, mask=None) == []
    monkeypatch.setattr(write.ui, "PreviewVideo", lambda files: files)
    monkeypatch.setattr(write.io, "NodeOutput", lambda ui: ui)
    assert preview.execute(None, 24, 832, enabled=False) == []


def _planes(path):
    """Every decoded frame's planes, as 16-bit arrays: [frames][plane] -> [H, W]."""
    with av.open(path) as c:
        frames = list(c.decode(video=0))
    return frames[0].format.name, [[np.frombuffer(bytes(p), "<u2").reshape(f.height, -1)[:, :f.width].astype(int)
                                    for p in f.planes] for f in frames]


def test_element_writes_the_matte_as_full_range_alpha_and_leaves_the_color_alone(tmp_path):
    """A ramp matte comes back on its nearest 10-bit code everywhere, 0 and 1023 included (full range, not video
    range), and the Y, U and V planes are the same as the opaque file's. (On grain or noise they differ: with alpha,
    prores_ks spends more bits on the picture too.)"""
    rng = np.random.default_rng(1)
    y, x = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    images = torch.stack([x, y, (x + y) / 2], -1)[None].repeat(3, 1, 1, 1)
    matte = torch.linspace(0, 1, W).view(1, 1, W).expand(3, H, W).contiguous()
    matte[1] = torch.from_numpy(rng.uniform(0, 1, (H, W)).astype(np.float32))
    _write(str(tmp_path / "e.mov"), images, RATE, ELEMENT, matte=matte)
    _write(str(tmp_path / "o.mov"), images, RATE, ELEMENT)
    fmt, element = _planes(str(tmp_path / "e.mov"))
    opaque_fmt, opaque = _planes(str(tmp_path / "o.mov"))
    assert (fmt, opaque_fmt) == ("yuva444p12le", "yuv444p12le")
    a16 = (matte * 65535).round().to(torch.int64).numpy()                  # as the node hands it to the encoder
    want = (a16 * 1023 + 32767) // 65535
    assert np.abs(want - matte.double().numpy() * 1023).max() < 0.51       # the nearest 10-bit code
    for t in range(3):
        a = element[t][3]
        assert np.array_equal(a, (want[t] << 2) | (want[t] >> 8))          # 10 bits, replicated to 12
        assert np.array_equal(element[t][:3], opaque[t])
    assert element[0][3].min() == 0 and element[0][3].max() == 4095


@pytest.mark.parametrize("fmt,alpha", [(f, False) for f in FORMATS if f != write.REVIEW] + [(ELEMENT, True)])
def test_the_review_copy_written_alongside_matches_a_separate_encode(tmp_path, monkeypatch, fmt, alpha):
    # On some CPUs, x264's slow preset doesn't always repeat itself: about 1 in 25 encodes of the same frames differs in a
    # few blocks, with one thread too. It does with asm=0 or with this preset, and this test is about the frames.
    monkeypatch.setitem(FORMATS[write.REVIEW], "options", {"crf": "10", "preset": "ultrafast"})
    images, sound = torch.rand(N, H, W, 3), _audio(int(SR * N * Fraction(RATE) ** -1))
    matte = torch.rand(N, H, W) if alpha else None
    ext = FORMATS[fmt]["ext"]
    together, alone = [[str(tmp_path / (name + end)) for end in ("." + ext, "_review.mp4")] for name in ("both", "alone")]
    _write(together[0], images, RATE, fmt, sound, matte, review=together[1])
    _write(alone[0], images, RATE, fmt, sound, matte)
    _write(alone[1], images, RATE, write.REVIEW, sound)

    def content(path):
        with av.open(path) as c:
            frames = [f for f in c.decode() if isinstance(f, av.VideoFrame)]
            c.seek(0)
            samples = sum(f.samples for f in c.decode(audio=0))
        depth = 1 if frames[0].format.name == "yuv420p" else 2
        return samples, [[np.frombuffer(bytes(p), np.uint8).reshape(p.height, -1)[:, :p.width * depth] for p in f.planes]
                         for f in frames]

    for a, b in zip(together, alone):
        (samples, frames), (wanted_samples, wanted) = content(a), content(b)
        assert len(frames) == len(wanted) == N and samples == wanted_samples
        assert all(np.array_equal(p, q) for f, g in zip(frames, wanted) for p, q in zip(f, g))


def test_a_source_size_export_reads_the_film_once(node, tmp_path, monkeypatch):
    shot = str(tmp_path / "plate.mov")
    _write(shot, torch.rand(3, 96, 160, 3), RATE, next(iter(FORMATS)))
    images, _, _, source = proxy._decode(shot, 48, True, True)
    reads, real = [], proxy._reread
    monkeypatch.setattr(proxy, "_reread", lambda *a: reads.append(a) or real(*a))
    write.WriteVideo.execute(images, 24.0, "test", ELEMENT, True, source=source, coverage=torch.ones(1, 48, 80),
                             matte=torch.ones(1, 48, 80))
    assert len(reads) == 1
    assert _planes(str(tmp_path / "test_00001_.mov"))[0] == "yuva444p12le"
    with av.open(str(tmp_path / "test_00001_review.mp4")) as c:
        assert [(f.width, f.height) for f in c.decode(video=0)] == [(160, 96)] * 3


def test_a_matte_of_another_size_or_a_single_frame_is_fitted(tmp_path):
    matte = torch.zeros(1, H // 2, W // 2)
    matte[:, :, W // 4:] = 1
    _write(str(tmp_path / "e.mov"), torch.rand(2, H, W, 3), RATE, ELEMENT, matte=matte.expand(2, -1, -1))
    _, planes = _planes(str(tmp_path / "e.mov"))
    for frame in planes:
        assert frame[3][:, :W // 2 - 1].max() == 0 and frame[3][:, W // 2 + 1:].min() == 4095


def test_patching_a_stub_restores_it_for_later_tests():
    # The fixture below patches stubbed ComfyUI names; undoing that once deleted them, and test_proxy.py then failed
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(write.ui, "PreviewVideo", None)
        patch.setattr(write.WriteVideo, "hidden", None)
    assert callable(write.ui.PreviewVideo) and write.WriteVideo.hidden is None


@pytest.fixture
def node(tmp_path, monkeypatch):
    monkeypatch.setattr(write.folder_paths, "get_output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(write.folder_paths, "get_save_image_path", lambda *a: (str(tmp_path), "test", 1, "", ""))
    monkeypatch.setattr(write, "args", SimpleNamespace(disable_metadata=False))
    monkeypatch.setattr(write.WriteVideo, "hidden", SimpleNamespace(prompt=None))
    monkeypatch.setattr(write.ui, "PreviewText", lambda text: text)
    monkeypatch.setattr(write.ui, "PreviewVideo", lambda files: SimpleNamespace(as_dict=lambda: {}))
    monkeypatch.setattr(write.io, "NodeOutput", lambda path, ui: ui if isinstance(ui, str) else ui["text"][0])

    def run(fmt, matte=None, **kwargs):
        report = write.WriteVideo.execute(torch.rand(2, H, W, 3), 24.0, "test", fmt, True, matte=matte, **kwargs)
        with open(str(tmp_path / "test_00001_.json"), encoding="utf-8") as f:
            side = json.load(f)
        return report, side, str(tmp_path / ("test_00001_." + FORMATS[fmt]["ext"]))
    return run


def test_node_records_straight_alpha_and_warns_when_the_format_has_none(node, tmp_path):
    report, side, path = node(ELEMENT, torch.ones(1, H, W))
    assert side["alpha"] == "straight" and "straight alpha" in report and "WARNING" not in report
    assert _planes(path)[0] == "yuva444p12le"
    assert _planes(str(tmp_path / "test_00001_review.mp4"))[0] == "yuv420p"     # the review copy stays opaque
    report, side, path = node(ELEMENT)
    assert "alpha" not in side and "alpha" not in report and _planes(path)[0] == "yuv444p12le"
    for fmt in list(FORMATS)[:3]:
        report, side, path = node(fmt, torch.ones(1, H, W))
        assert "alpha" not in side
        assert "\nWARNING: the matte is connected, but %s has no alpha" % fmt.split(",")[0] in report
        assert _planes(path)[0] == DECODED.get((FORMATS[fmt]["codec"], FORMATS[fmt]["pix"]), FORMATS[fmt]["pix"])


def test_report_says_what_was_written(node):
    report, side, path = node(next(iter(FORMATS)))
    assert "\n%dx%d, 2 frames at 24 fps, 0.08 s." % (W, H) in report


def test_source_size_element_keeps_the_matte_inside_the_coverage(node, tmp_path):
    """At source size the frame is the plate outside the coverage, so alpha is 0 there even where the matte is 1, and
    the matte is scaled up with the finished frames inside it."""
    from filmcomp.proxy import _decode
    shot = str(tmp_path / "plate.mov")
    plate = torch.full((3, 96, 160, 3), 0.2)
    plate[:, :, ::2, :] = 0.8
    _write(shot, plate, RATE, next(iter(FORMATS)))
    images, _, _, source = _decode(shot, 48, True, True)
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 20:60] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, :, 40:] = 1                     # the right half, which reaches past the coverage
    track = dict(width=80, height=48, matrices=[np.eye(3)] * 3)
    report = write.WriteVideo.execute(images.fill_(1), 24.0, "test", ELEMENT, False, source=source, track=track,
                                      coverage=coverage, matte=matte)
    assert "\nWARNING: the matte reaches past the coverage in 3 of 3 frames, and up to 68% of it is cut" in report
    fmt, planes = _planes(str(tmp_path / "test_00001_.mov"))
    assert fmt == "yuva444p12le" and len(planes) == 3
    for frame in planes:
        a = frame[3]
        assert a.shape == (96, 160)
        assert a[30:66, 84:116].min() == 4095            # matte 1, inside the coverage
        assert a[30:66, 4:76].max() == 0                 # matte 0, inside the coverage
        # outside the coverage and its feathered edge (about 4 working pixels)
        assert a[:12].max() == 0 and a[84:].max() == 0 and a[:, 136:].max() == 0


def test_source_size_element_does_not_warn_about_a_soft_matte_edge_at_the_coverage_edge(node, tmp_path):
    """A matte that ends at the coverage's edge, with a soft edge half outside it, stays inside the coverage's own
    feathered edge, so nothing is reported as cut."""
    import cv2
    from filmcomp.proxy import _decode
    shot = str(tmp_path / "plate.mov")
    _write(shot, torch.full((3, 96, 160, 3), 0.5), RATE, next(iter(FORMATS)))
    images, _, _, source = _decode(shot, 48, True, True)
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 20:60] = 1
    matte = torch.from_numpy(cv2.GaussianBlur(coverage[0].numpy(), (0, 0), 2))[None].repeat(3, 1, 1)
    assert matte[0, 24, 17] > 0.05                      # the soft edge reaches 3 working pixels past the coverage
    track = dict(width=80, height=48, matrices=[np.eye(3)] * 3)
    report = write.WriteVideo.execute(images, 24.0, "test", ELEMENT, False, source=source, track=track,
                                      coverage=coverage, matte=matte)
    assert "straight alpha" in report and "WARNING" not in report


def _source_size_report(tmp_path, plate_hw, coverage, matte):
    """Write Video's report for a ProRes 4444 element delivered at source size, identity camera, 48 px working."""
    from filmcomp.proxy import _decode
    shot = str(tmp_path / "plate.mov")
    _write(shot, torch.full((3, *plate_hw, 3), 0.5), RATE, next(iter(FORMATS)))
    images, _, _, source = _decode(shot, 48, True, True)
    track = dict(width=images.shape[2], height=48, matrices=[np.eye(3)] * 3)
    return write.WriteVideo.execute(images, 24.0, "test", ELEMENT, False, source=source, track=track,
                                    coverage=coverage, matte=matte)


def test_source_size_element_warns_about_a_faint_matte_past_the_coverage(node, tmp_path):
    """A translucent element (smoke, a fade) is cut by the coverage like an opaque one: a matte of 0.4 over the right
    half lost 68% of its alpha with no warning, because no pixel of it was mostly opaque."""
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 20:60] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, :, 40:] = 0.4
    report = _source_size_report(tmp_path, (96, 160), coverage, matte)
    assert "\nWARNING: the matte reaches past the coverage in 3 of 3 frames, and up to 68% of it is cut" in report


def test_source_size_element_does_not_warn_at_the_frame_edge(node, tmp_path):
    """Full coverage and a matte reaching the frame's edge: the warp pulls the blend down at the outermost pixels at 4x,
    which isn't the matte reaching past the coverage."""
    full = torch.ones(3, 48, 80)
    report = _source_size_report(tmp_path, (192, 320), full, full.clone())
    assert "straight alpha" in report and "WARNING" not in report
    matte = torch.zeros(3, 48, 80)
    matte[:, 10:30, 50:] = 1
    report = _source_size_report(tmp_path, (192, 320), full, matte)
    assert "WARNING" not in report


def test_source_size_element_reports_a_small_cut_as_under_1_percent(node, tmp_path):
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 20:60] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, 14:34, 22:58] = 1
    matte[:, 20:24, 58:63] = 1                 # a small opaque piece 3 working pixels past the coverage
    report = _source_size_report(tmp_path, (192, 320), coverage, matte)
    assert "in 3 of 3 frames, and under 1% of it is cut from the alpha." in report


@pytest.mark.parametrize("pans, columns, plate_hw", [((0, 4, 8), 16, (96, 160)), ((0, 0.5, 1), 8, (96, 160)),
                                                    ((0, 1, 2), 8, (96, 160)), ((0, 0.25, 0.3), 8, (192, 320))])
def test_source_size_element_warns_when_a_pan_moves_the_frame_past_the_canvas(node, tmp_path, pans, columns,
                                                                               plate_hw):
    """Stabilize's canvas the size of the frames, full coverage, and a camera that pans: the frames that reach past the
    canvas get no alpha there, so a matte at that edge is cut, even by half a working pixel. Repeating the coverage's
    border read it as covered there; the report now gives the share of the matte's alpha the written file loses."""
    from filmcomp.proxy import _decode
    shot = str(tmp_path / "plate.mov")
    _write(shot, torch.full((3, *plate_hw, 3), 0.5), RATE, next(iter(FORMATS)))
    images, _, _, source = _decode(shot, 48, True, True)
    track = dict(width=80, height=48, matrices=[np.array([[1, 0, x], [0, 1, 0], [0, 0, 1]], float) for x in pans])
    matte = torch.zeros(3, 48, 80)
    matte[:, 12:36, 80 - columns:] = 1
    report = write.WriteVideo.execute(images, 24.0, "test", ELEMENT, False, source=source, track=track,
                                      coverage=torch.ones(3, 48, 80), matte=matte)
    cut = re.search(r"\nWARNING: the matte reaches past the coverage in 2 of 3 frames, and up to (\d+)% of it is cut",
                    report)
    assert cut
    _, planes = _planes(str(tmp_path / "test_00001_.mov"))
    area = (plate_hw[0] // 48) ** 2 * float(matte[0].sum())
    lost = max(1 - float(frame[3].sum()) / 4095 / area for frame in planes)
    assert abs(int(cut.group(1)) - 100 * lost) <= 2


@pytest.mark.parametrize("opacity", [(0.4, 0.4, 0.4), (1.0, 0.45, 0.2)])
def test_source_size_element_warns_about_a_translucent_matte_just_past_the_coverage(node, tmp_path, opacity):
    """A wide translucent element, or one fading out, that reaches 4 working pixels past the coverage loses that strip
    of its alpha (3% of it) like an opaque one. Judged by a fixed opacity of 0.5, the 0.4 matte gave no warning and the
    fade counted one frame of three."""
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 4:74] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, 14:34, 6:78] = torch.tensor(opacity)[:, None, None]
    report = _source_size_report(tmp_path, (96, 160), coverage, matte)
    assert "\nWARNING: the matte reaches past the coverage in 3 of 3 frames" in report


@pytest.mark.parametrize("opacity", [(0.04, 0.04, 0.04), (0.10, 0.06, 0.04)])
def test_source_size_element_warns_about_a_nearly_invisible_matte_past_the_coverage(node, tmp_path, opacity):
    """A matte of 0.04 over the right half lost 68% of its alpha with no warning: below 0.05 the check was skipped,
    and a fade through 0.10, 0.06 and 0.04 counted 2 frames of 3."""
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 12:36, 20:60] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, :, 40:] = torch.tensor(opacity)[:, None, None]
    report = _source_size_report(tmp_path, (96, 160), coverage, matte)
    assert "\nWARNING: the matte reaches past the coverage in 3 of 3 frames, and up to 68% of it is cut" in report


def test_source_size_element_warns_about_a_translucent_shadow_past_the_coverage(node, tmp_path):
    """An opaque body with a 40% shadow reaching past the coverage: the body sets the matte's peak, so the shadow was
    under half of it, and under 3% of the matte's weight, and the cut went unreported."""
    coverage = torch.zeros(3, 48, 80)
    coverage[:, 4:44, 5:55] = 1
    matte = torch.zeros(3, 48, 80)
    matte[:, 8:38, 10:50] = 1                  # the body, inside the coverage
    matte[:, 38:40, 30:70] = 0.4               # its shadow, reaching 15 working pixels past the coverage
    report = _source_size_report(tmp_path, (96, 160), coverage, matte)
    assert "\nWARNING: the matte reaches past the coverage in 3 of 3 frames, and under 1% of it is cut" in report
