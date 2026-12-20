"""Measurement modes shared by Match Film Optics and Film Grain Match."""
import hashlib
import json

import torch

import comfy.model_management
from comfy_api.latest import io


AUTOMATIC = "Automatic"
ONCE = "Measure once"
MANUAL = "Manual"
MODES = [AUTOMATIC, ONCE, MANUAL]


def mode_input():
    # Keep the old id and position for saved workflows and accept existing BOOLEAN links and API prompts.
    choice = io.Combo.Input("auto_detect", display_name="measurement", options=MODES, default=AUTOMATIC,
                            tooltip="Automatic follows changes to the shot. Measure once fills the controls and "
                                    "switches to Manual after a successful measurement. Choose Manual to tune by eye.")
    return io.MultiType.Input(choice, [io.Boolean])


def state_input():
    # The Remeasure widget stores the last successful measurement with this node in the workflow.
    return io.Custom("FILMCOMP_MEASUREMENT").Input("measurement_state", optional=True, extra_dict={"socketless": True})


def mode(value):
    if isinstance(value, bool):
        return ONCE if value else MANUAL
    if value not in MODES:
        raise ValueError("Choose Automatic, Measure once or Manual.")
    return value


def fingerprint(auto_detect, measurement_state):
    # A one-shot request needs a fresh executed event, even for an identical cached prompt.
    if auto_detect is True or auto_detect == ONCE or (auto_detect == AUTOMATIC and _forced(measurement_state)):
        return float("nan")
    return None


def _forced(state):
    return isinstance(state, str) and state.startswith("!")


def _identity(tensor):
    """Include every frame and small mask edits. Stream one frame at a time, keeping no pixels in the workflow."""
    if tensor is None:
        return None
    digest = hashlib.sha256(str((tuple(tensor.shape), tensor.dtype)).encode())
    for frame in tensor.detach():
        comfy.model_management.throw_exception_if_processing_interrupted()
        # An added unit-stride axis also handles one-pixel slices and dtypes NumPy cannot represent.
        digest.update(frame.cpu().contiguous().unsqueeze(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _read(state):
    if not isinstance(state, str) or len(state) > 4096:
        return None
    try:
        data = json.loads(state.removeprefix("!"))
    except (ValueError, RecursionError):
        return None
    if (isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("inputs"), dict)
            and isinstance(data.get("values"), dict)):
        return data
    return None


class Measurement:
    """The saved record is evidence for reuse. Only the actual node controls ever drive a manual render."""

    def __init__(self, choice, state, values, **inputs):
        self.mode = mode(choice)
        self.legacy = isinstance(choice, bool)
        saved = _read(state)
        self.inputs = {}
        self.changed = []
        self.adjusted = False
        if saved or self.mode != MANUAL:
            for key, value in inputs.items():
                # Manual optics intentionally allows the reference to be disconnected after measuring.
                if self.mode == MANUAL and key == "film" and value is None:
                    continue
                self.inputs[key] = _identity(value) if torch.is_tensor(value) else value
            if saved:
                self.changed = [k for k, v in self.inputs.items() if saved["inputs"].get(k) != v]
                self.adjusted = saved["values"] != values
        self.measure = self.mode == ONCE or (self.mode == AUTOMATIC and (
            _forced(state) or not saved or self.inputs != saved["inputs"] or self.adjusted))
        self.reused = bool(saved and not self.measure and not self.adjusted)

    def result(self, lines, detected):
        """Send controls and their provenance together, only after successful calibration."""
        ui = {}
        info = {"mode": self.mode}
        if detected:
            values = {k: v for k, v in detected.items() if k != "auto_detect"}
            info["state"] = json.dumps({"version": 1, "inputs": self.inputs, "values": values}, separators=(",", ":"))
            next_mode = AUTOMATIC if self.mode == AUTOMATIC else MANUAL
            ui["filmcomp_detected"] = (dict(values, auto_detect=False if self.legacy else next_mode),)
            if self.legacy:
                status = "Measured this shot with auto_detect enabled."
            elif self.mode == AUTOMATIC:
                status = "Automatic. Measured this shot."
            else:
                status = "Measured once. Switched to Manual for tuning."
        elif self.measure:
            status = f"{self.mode}. No reliable measurement. Controls unchanged."
            info["failed"] = True
        elif self.mode == AUTOMATIC:
            status = "Automatic. Reusing measurements for the same inputs."
        elif self.adjusted:
            status = "Manual. Adjusted since measurement."
        elif self.reused:
            status = "Manual. Using measured values."
        else:
            status = "Manual. Using the current controls."
        # Keep specific warnings (such as a short film input) at the top of the report.
        first = next((i for i, line in enumerate(lines) if not line.startswith("WARNING")), len(lines))
        lines.insert(first, status)
        if self.changed and not detected:
            info["changed"] = self.changed
            action = "set auto_detect to true" if self.legacy else "click Remeasure"
            lines.insert(0, f"WARNING: Inputs changed since measurement ({', '.join(self.changed)}). "
                         f"Check the settings or {action} and run again.")
        ui["filmcomp_measurement"] = (info,)
        text = "\n".join(lines)
        ui["text"] = (text,)
        return text, ui
