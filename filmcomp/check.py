"""Read-only shot diagnostics. Keep observations separate from suggested adjustments."""
import math

import cv2
import numpy as np
import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from . import optics, profile_grain
from .grain import _Filters
from .ops import REPORTING, REPORT_TIP
from .profile import _check
from .profile_io import CATEGORY, FilmProfile, validate


def _scan(images, name, warnings, notes, progress):
    """Return suspected cut frames and whether darkness limited the check."""
    h, w = images.shape[1:3]
    step = max(1, math.ceil(max(h, w) / 384))
    black = white = (0., 0)
    previous = None
    changes = [0.]
    levels = []
    for i, frame in enumerate(images):
        comfy.model_management.throw_exception_if_processing_interrupted()
        rgb = frame[::step, ::step, :3].detach().cpu().float().numpy()
        if not np.isfinite(rgb).all():
            raise ValueError(f"Check Shot found invalid RGB values in {name} frame {i}. Check the upstream render.")
        y = rgb @ optics._LUMA
        dark, bright = (y <= 1 / 255).mean(), (y >= 254 / 255).mean()
        if dark > black[0]:
            black = dark, i
        if bright > white[0]:
            white = bright, i
        thumb = cv2.resize(rgb, (48, 32), interpolation=cv2.INTER_AREA)
        # The upper quartile tracks exposure without letting a few lights in
        # an otherwise dark scene set the threshold for the whole picture.
        levels.append(float(np.percentile(thumb.max(axis=2), 75)))
        if previous is not None:
            # A change over most of the picture matters more than a small moving object.
            changes.append(float(np.median(np.abs(thumb - previous).max(axis=2))))
        previous = thumb
        progress.update(1)

    changes.append(0.)
    cuts = []
    limited = False
    for i in range(1, len(images)):
        # Use the brighter frame. Keep the daylight threshold and a floor of
        # about eight 8-bit levels for noise near black.
        threshold = min(0.12, 0.2 * max(levels[i - 1], levels[i]))
        if threshold < 0.03:
            threshold = 0.03
            limited = True
        # Compare raw changes to discount steady pans, fades and one-frame flashes.
        if changes[i] > max(threshold, 2 * changes[i - 1], 2 * changes[i + 1]):
            cuts.append(i)
    if cuts:
        frames = ", ".join(map(str, cuts[:6])) + (" and more" if len(cuts) > 6 else "")
        where = "frame" if len(cuts) == 1 else "frames"
        warnings.append(f"Possible cut in {name} at {where} {frames}. Inspect the transition and split before matching.")
    elif limited:
        notes.append(f"Very dark frames in the {name} can hide cuts. Step through the darkest sections to check.")
    for (amount, index), label in [(black, "crushed blacks"), (white, "clipped highlights")]:
        if amount >= 0.02:
            warnings.append(f"Possible {label} in {name} frame {index} ({amount:.1%}). Check levels before matching.")
    notes.append(f"{name.capitalize()} coverage up to {black[0]:.1%} near black and {white[0]:.1%} near white.")
    return cuts, limited


def _directional_blur(a, b, dis):
    """One vote from a moving region. A soft frame or fast movement alone is insufficient."""
    flow = dis.calc(a, b, None)
    speed = np.linalg.norm(flow, axis=-1)
    if np.count_nonzero(speed >= 4) < 128:
        return None
    y, x = np.indices(a.shape, dtype=np.float32)
    warped = cv2.remap(b, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # Count flow only where following it explains a visible change.
    raw = cv2.GaussianBlur(cv2.absdiff(a, b), (0, 0), 2)
    error = cv2.GaussianBlur(cv2.absdiff(a, warped), (0, 0), 2)
    use = (speed >= 4) & (raw >= 5) & (error < raw * 0.7)
    use[:4] = use[-4:] = use[:, :4] = use[:, -4:] = False
    if use.sum() < 128:
        return None
    u, v = (flow[use] / speed[use, None]).T

    def slopes(gray):
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)[use]
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)[use]
        return np.mean(np.abs(u * dx + v * dy)), np.mean(np.abs(v * dx - u * dy))

    # Compare fine slopes along and across motion, normalizing by coarse structure.
    # This discounts subjects that already have a strong orientation, such as a road.
    along, across = slopes(a)
    coarse_along, coarse_across = slopes(cv2.GaussianBlur(a, (0, 0), 2.5))
    if min(coarse_along, coarse_across) < 0.4:
        return None
    return along < 0.9 * across and along * coarse_across < 0.85 * across * coarse_along


def _motion(images, warnings, notes):
    n, h, w = images.shape[:3]
    scale = min(1., 640 / max(h, w))
    if n < 3 or min(h, w) * scale < 32:
        notes.append("Motion blur check needs at least three frames and enough image detail.")
        return

    def gray(i):
        rgb = images[i, ..., :3].detach().cpu().float().numpy()
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return (np.clip(rgb @ optics._LUMA, 0, 1) * 255).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    votes = []
    for i in np.linspace(0, n - 2, min(n - 1, 8)).round().astype(int):
        comfy.model_management.throw_exception_if_processing_interrupted()
        vote = _directional_blur(gray(i), gray(i + 1), dis)
        if vote is not None:
            votes.append(vote)
    if len(votes) < 2:
        notes.append("Too little trackable fast movement to judge motion blur.")
    elif sum(votes) >= math.ceil(2 * len(votes) / 3):
        warnings.append("Possible existing motion blur. Try disabling motion_blur in Finish Shot to avoid adding more.")
        notes.append(f"Directional softness follows motion in {sum(votes)} of {len(votes)} usable frame pairs.")
    else:
        notes.append(f"No consistent directional blur in {len(votes)} usable frame pairs.")


def _softness(images, reference, profile, edge, warnings, notes):
    source = optics._measure(images, edge)[-1]
    if source is None:
        warnings.append("Too few consistent edges to judge sharpness. Check a shot with clearer edges.")
        return
    if reference is not None:
        target = optics._measure(reference, edge)[-1]
    elif profile is not None:
        target = profile["optics"]["edge_variance"]
        if target is not None and target >= 0:
            size = min(profile_grain.MAX_EDGE, max(profile["width"], profile["height"]))
            # Even a perfect step has rise / peak slope of one in optics._edge_variance.
            # Downscaling a profile cannot make its step sharper than this sampling limit.
            target = max(1 / (2 * math.pi), target * (edge / size) ** 2)
    else:
        notes.append(f"Edge softness {math.sqrt(source):.2f} px.")
        return
    if target is None or target < 0:
        warnings.append("No reliable reference edges. Try a reference with more high-contrast detail.")
        return
    a, b = math.sqrt(source), math.sqrt(target)
    notes.append(f"Edge softness {a:.2f} px vs {b:.2f} px at a {edge} px long edge.")
    # Leave a margin for composition and focus differences between shots.
    if abs(a - b) > max(0.2, 0.2 * max(a, b)):
        if a < b:
            warnings.append("Sharper than the reference. Try enabling optics in Finish Shot.")
        else:
            warnings.append("Softer than the reference. Check focus and reduce any added optical softness.")


def _grain_target(images, reference, profile, edge, filters, warnings, notes):
    moving = len(images) > 1
    target = None
    if reference is not None:
        moving = moving and len(reference) > 1
        target = profile_grain._measure(reference, edge, moving, filters)
    elif profile is not None:
        if profile["grain_mode"] == "off":
            notes.append("Grain was disabled in the profile. Checking the shot alone.")
        elif profile["grain_mode"] == "moving" and not moving:
            notes.append("A still cannot be compared with a moving grain profile.")
        elif profile["grain"]:
            # Use a saved measurement at a size the render can reach without upscaling.
            target = next((s for s in profile["grain"] if s["edge"] <= edge), None)
            if target is not None:
                edge = target["edge"]
                moving = profile["grain_mode"] == "moving"
            else:
                warnings.append("No profile grain scale fits this render. Check with the original reference.")
        else:
            warnings.append("No usable profile grain. Analyze a shot with more flat, unclipped areas.")
    if reference is not None and target is None:
        warnings.append("Too few reference grain samples. Choose a clip with flat, unclipped areas.")
    return target, edge, moving


def _grain(images, reference, profile, edge, warnings, notes):
    """Compare measured tones only. Never fill missing tones or compare moving with spatial grain."""
    filters = _Filters(torch.device(comfy.model_management.get_torch_device()))
    target, edge, moving = _grain_target(images, reference, profile, edge, filters, warnings, notes)

    def levels(stats):
        return {i: np.asarray(row) for i, row in enumerate(stats["levels"]) if row is not None} if stats else {}

    temporal, spatial = {}, {}
    if moving or len(images) >= 3:
        temporal = levels(profile_grain._measure(images, edge, True, filters))
    if not moving or (len(images) >= 3 and temporal):
        spatial = levels(profile_grain._measure(images, edge, False, filters))
    common = temporal.keys() & spatial.keys()
    if len(images) >= 3 and common:
        # Fine spatial texture that stays in place can also be fixed picture detail.
        fine = np.median([spatial[i][0].mean() for i in common])
        change = np.median([temporal[i][0].mean() for i in common])
        if fine >= 0.6 and change < 0.35 * fine:
            warnings.append("Possible frozen grain or fixed detail. Step through a flat area before adding moving grain.")
    source = temporal if moving else spatial
    if not source:
        warnings.append("Too few grain samples. Try a larger shot with flat, unclipped areas.")
        return
    label = "Moving grain" if moving else "Per-frame grain"
    if target is None:
        amount = np.mean(list(source.values()))
        notes.append(f"{label} {amount:.2f} in 8-bit levels at a {edge} px long edge.")
        return
    other = levels(target)
    shared = source.keys() & other.keys()
    if not shared:
        warnings.append("No shared tones for grain. Try a reference with similar lighting.")
        return
    a, b = (np.mean([values[i] for i in shared]) for values in (source, other))
    tones = ", ".join(profile_grain.TONES[i] for i in sorted(shared))
    notes.append(f"{label} {a:.2f} vs {b:.2f} in 8-bit levels at {edge} px ({tones}).")
    if abs(a - b) > max(0.15, 0.30 * b):
        if a < b:
            warnings.append("Less grain than the reference. Try enabling grain in Finish Shot.")
        else:
            warnings.append("More grain than the reference. Reduce grain strength or skip the extra grain pass.")


class CheckShot(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompCheckShot", display_name="FilmComp: Check Shot", category=CATEGORY,
            search_aliases=["filmcomp", "shot diagnostics", "check grain", "check focus", "detect cuts", "clipping"],
            description="Check a shot for cuts, clipped levels, frozen grain and existing motion blur. Connect a "
                        "reference or film profile to compare sharpness and grain. The original frames pass through.",
            inputs=[
                io.Image.Input("images", tooltip="One continuous sRGB shot. Frame numbers start at 0."),
                io.Image.Input("reference", optional=True, tooltip="Optional film clip or still. Choose similar lighting "
                               "and subject matter. Size and length can differ."),
                FilmProfile.Input("profile", optional=True, tooltip="Use a profile from Analyze Film or Load Film Profile "
                                  "instead of a reference. A profile contains no frames to check for cuts."),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The checked shot, unchanged."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP),
                     io.Boolean.Output(display_name="has_warnings", tooltip="True when the report includes a warning.")],
            is_output_node=True, **REPORTING,
        )

    @classmethod
    def execute(cls, images, reference=None, profile=None):
        _check(images, "Check Shot")
        if reference is not None and profile is not None:
            raise ValueError("Check Shot needs either reference or profile. Disconnect one to choose the target.")
        n, h, w = images.shape[:3]
        edge = min(profile_grain.MAX_EDGE, max(h, w))
        if reference is not None:
            _check(reference, "Check Shot reference")
            edge = min(edge, max(reference.shape[1:3]))
        elif profile is not None:
            validate(profile)
            edge = min(edge, max(profile["width"], profile["height"]))

        warnings, notes = [], []
        progress = comfy.utils.ProgressBar(n + (len(reference) if reference is not None else 0) + 3)
        cuts, limited = _scan(images, "shot", warnings, notes, progress)
        ref_cuts, ref_limited = [], False
        if reference is not None:
            ref_cuts, ref_limited = _scan(reference, "reference", warnings, notes, progress)
        header = f"{n} frame{'s' if n != 1 else ''} at {w} x {h}."
        if cuts or ref_cuts:
            notes.append("Skipped shot-wide measurements because a cut can mix different scenes.")
            progress.update(3)
        else:
            _softness(images, reference, profile, edge, warnings, notes)
            progress.update(1)
            _grain(images, reference, profile, edge, warnings, notes)
            progress.update(1)
            _motion(images, warnings, notes)
            progress.update(1)
            if reference is not None:
                header += " Shot vs reference."
            elif profile is not None:
                header += " Shot vs film profile."
            else:
                notes.append("Connect a reference or profile to compare sharpness and grain.")
            if n > 1 and not (limited or ref_limited):
                header += " No obvious cuts."
        lines = ["WARNING: " + message for message in warnings] or ["No warnings from the available checks."]
        report = "\n".join([*lines, "", header, *notes])
        return io.NodeOutput(images, report, bool(warnings), ui={"text": (report,)})


NODES = [CheckShot]
