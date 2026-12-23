"""Finish a render from a reference shot, a reusable film profile, or a grain preset."""
import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from . import film_grain, profile as profiles
from .motion import MatchMotionBlur
from .ops import REPORTING, REPORT_TIP, _frames, _longer
from .profile_io import CATEGORY, FilmProfile, validate


def _result(images, lines):
    report = "\n".join(lines)
    return io.NodeOutput(images, report, ui={"text": (report,)})


def _frame_count(n):
    return "1 frame" if n == 1 else f"{n} frames"


def finish_controls():
    return [
        io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01,
                       tooltip="Blend the finished shot with the input. Zero bypasses every pass."),
        io.Boolean.Input("tone", default=True, tooltip="Match black and white points to the reference or profile."),
        io.Boolean.Input("color", default=True, tooltip="Match color cast and saturation at half strength."),
        io.Boolean.Input("optics", default=True, tooltip="Match softness and lens effects supported by the "
                         "measurements. Already soft footage stays soft."),
        io.Boolean.Input("motion_blur", default=True, tooltip="Apply a 180-degree shutter to fast motion in "
                         "the render. Requires at least three frames. Turn off for unrelated images."),
        io.Boolean.Input("grain", default=True, tooltip="Add missing grain after motion blur. Without a "
                         "reference or profile, add the selected stock's grain."),
        io.Combo.Input("stock", options=film_grain.FilmGrain.STOCKS, default=film_grain.FilmGrain.STOCKS[0],
                       tooltip="Uses the preset's gauge. Ignored with a reference or profile. " + film_grain.STOCK_TIP),
        io.Int.Input("seed", default=0, min=0, max=0xffffffff, advanced=True, control_after_generate=False,
                     tooltip="Seed for grain. Keep it fixed while comparing settings."),
    ]


class FinishShot(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompFinishShot", display_name="FilmComp: Finish Shot", category=CATEGORY,
            search_aliases=["filmcomp", "film finish", "match film", "film look", "finish video"],
            description="Match tone, color and optics to a reference or film profile. Add motion blur before "
                        "grain. With images alone, use motion blur and stock grain.",
            inputs=[
                io.Image.Input("images", tooltip="The render to finish. Use one continuous shot in display-referred RGB."),
                io.Image.Input("reference", optional=True, tooltip="A film clip or still to measure. It can differ in "
                               "size and length. Leave this empty when using a profile."),
                FilmProfile.Input("profile", optional=True, tooltip="Reuse measurements from Analyze Film or Load "
                                  "Film Profile. Leave reference disconnected."),
                io.Mask.Input("mask", optional=True, tooltip="White applies the finish, black keeps the input. Use a "
                              "single mask or one per frame. Measurements use the whole shot."),
                *finish_controls(),
            ],
            outputs=[io.Image.Output(display_name="images", tooltip="The finished shot."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)], **REPORTING,
        )

    @classmethod
    def execute(cls, images, reference=None, profile=None, mask=None, strength=1.0, tone=True, color=True,
                optics=True, motion_blur=True, grain=True, stock=film_grain.FilmGrain.STOCKS[0], seed=0):
        profiles._check(images, "Finish Shot")
        if reference is not None and profile is not None:
            raise ValueError("Finish Shot: connect either reference or profile. Disconnect one to choose the look.")
        n, h, w = images.shape[:3]
        if mask is not None and mask.ndim == 2:
            mask = mask[None]
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Finish Shot", "mask")
        if not strength or not any((tone, color, optics, motion_blur, grain)):
            return _result(images, ["Finish Shot bypassed."])

        lines = [f"{_frame_count(n)} at {w} x {h}. Output mix {strength:.0%}" + (" through mask." if mask is not None else "."),
                 *longer]
        if motion_blur and n < 3:
            lines.append("Motion blur skipped. It needs at least 3 frames.")
            motion_blur = False
        if reference is None and profile is None:
            if tone or color or optics:
                lines.append("Tone, color and optics need a reference or profile.")
            tone = color = optics = False
        if not any((tone, color, optics, motion_blur, grain)):
            return _result(images, lines + ["No passes to apply."])

        if tone or color or optics or grain:
            if reference is not None:
                profiles._check(reference, "Finish Shot reference")
                lines.append(f"Measured {_frame_count(len(reference))} from the reference.")
                profile = profiles._measure_reference(reference, "auto" if grain else "off",
                                                      tone=tone, color=color, lens=optics, render_edge=max(h, w))
            elif profile is not None:
                validate(profile)
                lines.append(f"Using a film profile from {_frame_count(profile['frames'])}.")

        # Each pass sees the previous result. Keep one private batch and mix it through the mask only once.
        out = images.clone()
        if tone or color:
            profiles._grade(out, profile, float(tone), 0.5 if color else 0.0, lines)
        if optics:
            profiles._lens(out, profile, 1.0, lines)
        if motion_blur:
            _, report = MatchMotionBlur.blur(out, shutter=0.5, samples=9, min_motion=2.0, inplace=True)
            lines.append(report)
        if grain:
            if reference is not None and not profile["grain"]:
                lines.append("Grain skipped. No reliable grain samples in the reference.")
            elif profile is not None:
                lines.append(profiles._grain(out, profile, 1.0, seed))
            else:
                preset, _ = film_grain.stock_grain(stock, h, w, comfy.model_management.get_torch_device())
                film_grain.add_grain(out, preset, seed, 1.0, 1.0, 1.0, pbar=comfy.utils.ProgressBar(n), inplace=True)
                lines.append(f"Added stock grain from {stock}, seed {seed}.")
        profiles._mix(images, out, strength, mask)
        return _result(out, lines)


NODES = [FinishShot]
