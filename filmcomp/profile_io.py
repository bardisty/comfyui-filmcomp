"""Portable, versioned film measurements. Profiles are data only, never executable objects."""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

import folder_paths
from comfy_api.latest import io

from .ops import REPORTING, REPORT_TIP
from .profile_grain import MAX_EDGE

FilmProfile = io.Custom("FILM_PROFILE")
CATEGORY = "FilmComp/Grade"
FORMAT = "filmcomp.film-profile"
VERSION = 2         # version 1 holds the lengths of the chroma deviations per hue, and no colors to find the cast from
COLOR_SAMPLES = 1024       # per luma band
COLOR_STEPS = 4            # per 8-bit code
OPTICS = ("red_shift", "blue_shift", "chroma_variance", "bloom", "halation", "edge_variance")
FOLDER = "filmcomp_profiles"
EMPTY = "Save a profile, then refresh ComfyUI"
UNAVAILABLE = "Check output/filmcomp_profiles, then refresh ComfyUI"
MAX_BYTES = 256 * 1024


def _numbers(data, shape, low, high):
    if shape:
        return (isinstance(data, list) and len(data) == shape[0]
                and all(_numbers(x, shape[1:], low, high) for x in data))
    return type(data) in (int, float) and low <= data <= high and math.isfinite(data)


def validate(p):
    """Validate both loaded files and incoming sockets before running image operations."""
    if not isinstance(p, dict) or p.get("format") != FORMAT:
        raise ValueError("Expected a FilmComp film profile. Connect Analyze Film or Load Film Profile.")
    if type(p.get("version")) is not int or not 1 <= p["version"] <= VERSION:
        raise ValueError("Unsupported film profile version. Update FilmComp or analyze the reference again.")

    def check(ok, name):
        if not ok:
            raise ValueError(f"Invalid film profile field '{name}'. Analyze the reference again.")

    for key in ("width", "height", "frames"):
        check(type(p.get(key)) is int and 0 < p[key] <= 2**31 - 1, key)
    tone = p.get("tone")
    check(_numbers(tone, (4,), 0, 1) and tone == sorted(tone), "tone")
    color = p.get("color")
    check(isinstance(color, dict) and _numbers(color.get("cast"), (8, 3), -2, 2), "color.cast")
    valid = color.get("valid")
    check(isinstance(valid, list) and len(valid) == 8 and all(type(v) is bool for v in valid), "color.valid")
    check("spread" in color and (color["spread"] is None or _numbers(color["spread"], (), 0, 4)), "color.spread")
    check(_numbers(color.get("floor"), (), 0, 12), "color.floor")
    if p["version"] == 1:
        hues = color.get("hues")
        check(isinstance(hues, list) and len(hues) == 6 and all(
            isinstance(b, list) and len(b) <= 2048 and _numbers(b, (len(b),), 0, 4) and b == sorted(b, reverse=True)
            for b in hues) and (color["spread"] is None or any(hues)), "color.hues")
    else:
        limit = 255 * COLOR_STEPS

        def sampled(band):
            return (isinstance(band, list) and len(band) == 2 and all(isinstance(v, list) for v in band)
                    and len(band[0]) == len(band[1]) <= COLOR_SAMPLES
                    and all(type(v) is int and -limit <= v <= limit for axis in band for v in axis))

        colors = color.get("colors")
        check(isinstance(colors, list) and len(colors) == 8 and all(sampled(b) for b in colors), "color.colors")
        tones = color.get("tones")
        check(_numbers(tones, (8,), 0, 1) and all(bool(b[0]) == (t > 0) for b, t in zip(colors, tones))
              and (color["spread"] is None or any(tones)), "color.tones")
    lens = p.get("optics")
    check(isinstance(lens, dict) and all(k in lens and (lens[k] is None or _numbers(lens[k], (), -1024, 1024))
                                         for k in OPTICS), "optics")
    check(p.get("grain_mode") in ("moving", "per frame", "off"), "grain_mode")
    grain = p.get("grain")
    check(isinstance(grain, list) and len(grain) <= 5, "grain")
    last = min(MAX_EDGE, max(p["width"], p["height"])) + 1
    for scale in grain:
        check(isinstance(scale, dict) and type(scale.get("edge")) is int and 16 <= scale["edge"] < last, "grain.edge")
        last = scale["edge"]
        levels = scale.get("levels")
        check(isinstance(levels, list) and len(levels) == 3 and any(levels)
              and all(v is None or _numbers(v, (3, 3), 0, 1024) for v in levels), "grain.levels")
        corr = scale.get("correlation")
        check(_numbers(corr, (3, 3), -1, 1), "grain.correlation")
        m = np.asarray(corr)
        check(np.allclose(m, m.T, rtol=0, atol=1e-7) and np.allclose(m.diagonal(), 1)
              and np.linalg.eigvalsh(m).min() >= -1e-6, "grain.correlation")
    return p


def _directory():
    root = Path(folder_paths.get_output_directory()).resolve()
    folder = root / FOLDER
    if folder.resolve() != folder or folder.is_symlink():
        raise ValueError("Film profiles must be in a regular folder under the ComfyUI output directory.")
    return folder


def _name(stem):
    if (not isinstance(stem, str) or not re.fullmatch(r"[\w -]{1,100}", stem) or stem.strip() != stem
            or re.fullmatch(r"(?i)con|prn|aux|nul|com[1-9]|lpt[1-9]", stem)):
        raise ValueError("Use a profile name with letters, digits, spaces, underscores or hyphens, without a path.")
    return stem + ".json"


def _files():
    # glob() suppresses directory errors, making an unreadable folder look empty.
    try:
        candidates = list(_directory().iterdir())
    except FileNotFoundError:
        return []
    files = []
    for file in candidates:
        if file.suffix != ".json" or file.is_symlink() or not file.is_file():
            continue
        try:
            if _name(file.stem) == file.name:
                files.append(file.name)
        except ValueError:
            continue
    return sorted(files, key=str.casefold)


def _read(filename):
    if filename == UNAVAILABLE:
        raise ValueError("Cannot list film profiles. Use a readable, regular folder at output/filmcomp_profiles "
                         "and refresh ComfyUI.")
    if filename == EMPTY:
        raise ValueError(EMPTY + " to update the list of film profiles.")
    if not isinstance(filename, str) or not filename.endswith(".json"):
        raise ValueError("Select a FilmComp JSON profile.")
    path = _directory() / _name(filename[:-5])
    if path.is_symlink() or not path.is_file():
        raise ValueError("Film profile not found. Refresh ComfyUI and choose a file in output/filmcomp_profiles.")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Film profile exceeds the 256 KiB size limit.")
    return raw


def _same(path, data):
    """Whether a file already holds this profile, so that running a workflow again doesn't add numbered copies."""
    try:
        return not path.is_symlink() and path.stat().st_size <= 2 * MAX_BYTES and path.read_text(encoding="utf-8") == data
    except (OSError, UnicodeError):
        return False


class SaveFilmProfile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompSaveFilmProfile", display_name="FilmComp: Save Film Profile", category=CATEGORY,
            search_aliases=["filmcomp", "export profile", "save film look"],
            description="Save measurements to output/filmcomp_profiles as JSON. If the name is taken by other "
                        "measurements, the new file gets a number.",
            inputs=[FilmProfile.Input("profile", tooltip="From Analyze Film."), io.String.Input("name", default="film",
                    tooltip="A filename without an extension or folder.")],
            outputs=[io.String.Output(display_name="path", tooltip="The saved file, relative to the output folder.")], is_output_node=True,
        )

    @classmethod
    def execute(cls, profile, name):
        data = json.dumps(validate(profile), allow_nan=False, separators=(",", ":")) + "\n"
        if len(data.encode()) > MAX_BYTES:
            raise ValueError("Film profile exceeds the 256 KiB size limit.")
        filename = _name(name)
        folder = _directory()
        folder.mkdir(parents=True, exist_ok=True)
        index = 1
        while True:
            path = folder / filename
            try:
                with path.open("x", encoding="utf-8") as f:
                    f.write(data)
                saved = "Saved"
                break
            except FileExistsError:
                if _same(path, data):
                    saved = "Already saved as"
                    break
                index += 1
                suffix = f"_{index}"
                filename = _name(name[:100 - len(suffix)] + suffix)
        relative = f"{FOLDER}/{filename}"
        # The page then refreshes its lists, so that Load Film Profile shows the file
        return io.NodeOutput(relative, ui={"text": (f"{saved} {relative}.",), "filmcomp_profile": (filename,)})


class LoadFilmProfile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # ComfyUI registers the whole pack in one loop. A bad profile directory
        # must not prevent this node or the nodes after it from loading.
        try:
            options = _files() or [EMPTY]
        except (OSError, ValueError, RuntimeError):
            options = [UNAVAILABLE]
        return io.Schema(
            node_id="FilmCompLoadFilmProfile", display_name="FilmComp: Load Film Profile", category=CATEGORY,
            search_aliases=["filmcomp", "import profile", "load film look"],
            description="Load a JSON profile from output/filmcomp_profiles. Refresh ComfyUI to see files you copied there.",
            inputs=[io.Combo.Input("filename", options=options,
                                   tooltip="A profile that Save Film Profile wrote to output/filmcomp_profiles.")],
            outputs=[FilmProfile.Output(display_name="profile", tooltip="The film's measurements, for Apply Film Profile, Finish Shot, "
                                                                            "Finish Video or Check Shot."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)], **REPORTING,
        )

    @classmethod
    def fingerprint_inputs(cls, filename):
        return hashlib.sha256(_read(filename)).hexdigest()

    @classmethod
    def execute(cls, filename):
        try:
            profile = json.loads(_read(filename))
        except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
            raise ValueError("Cannot read the film profile. Select a valid FilmComp JSON file.") from exc
        p = validate(profile)
        report = f"Loaded {filename} from {p['frames']} reference frames at {p['width']} x {p['height']}."
        if p["version"] == 1:
            report += (" An older FilmComp saved this profile. It still works, but can read a large colored surface "
                       "as a color cast. Analyze the reference again to fix that.")
        return io.NodeOutput(p, report, ui={"text": (report,)})


NODES = [SaveFilmProfile, LoadFilmProfile]
