"""Camera tracking, stabilizing and restoring the camera move.

When a shot's camera pans or tilts, a model that regenerates a region has to reproduce that move inside the region,
and it rarely does so exactly: the new material slowly slides against the film around it. These nodes take the move
out first and put it back afterwards.

- Track Camera measures, for every frame, the homography that maps it onto a reference frame. It tracks features
  outside an exclude mask (the region you replace, people walking), fits each frame to the previous one, then refines
  every frame directly against the reference so the error doesn't build up over the shot.
- Stabilize warps frames (and a mask) onto the reference frame, so the camera holds still. Areas that the camera
  never saw in a frame are filled from the nearest edge and can be added to the mask so a model regenerates them.
- Restore Camera Move warps frames back with the same track, so the result moves exactly like the film again.

A pan or tilt from a fixed point is a homography for the whole picture, whatever the depth. A camera that also moves
through space (a dolly, handheld) shows parallax, and one homography can then only hold one plane still. Exclude
the parts at other depths or accept a little residual motion there.
"""

import math

import cv2
import numpy as np
import torch

from comfy_api.latest import io, ui
from .ops import REPORTING, REPORT_TIP, _Progress, _frames, _longer, _map_pool

CATEGORY = "FilmComp/Camera"
CameraTrack = io.Custom("FILMCOMP_CAMERA_TRACK")
MODELS = ["homography (pan, tilt, zoom)", "similarity (move, rotate, scale)", "translation"]


def _gray(img):
    """[H, W, 3] float 0-1 tensor -> uint8 gray numpy."""
    arr = img[..., :3].detach().cpu().numpy().astype(np.float32, copy=False)
    a = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def _fit(src, dst, model):
    """(3x3 matrix mapping src points onto dst points, inlier count), fitted robustly; (None, 0) if the fit fails."""
    if len(src) < 12:
        return None, 0
    if model == MODELS[0]:
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 1.0, maxIters=4000, confidence=0.999)
    elif model == MODELS[1]:
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.0)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        d = dst - src
        med = np.median(d, 0)
        inl = (np.abs(d - med).max(1) < 1.0)
        med = d[inl].mean(0) if inl.sum() >= 6 else med
        H = np.array([[1, 0, med[0]], [0, 1, med[1]], [0, 0, 1]], np.float64)
    if H is None:
        return None, 0
    return H.astype(np.float64), int(np.asarray(inl).sum())


_LK_PARAMS = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))


def _flow_pairs(a, b, mask, max_pts=3000, pts_a=None):
    """Features in a (where mask is 255), tracked into b with a forward-backward check -> (pts_a, pts_b)."""
    p = pts_a
    if p is not None and mask is not None and len(p):
        px = np.clip(np.rint(p[:, 0, 0]).astype(np.int32), 0, mask.shape[1] - 1)
        py = np.clip(np.rint(p[:, 0, 1]).astype(np.int32), 0, mask.shape[0] - 1)
        p = p[mask[py, px] > 0]
        if len(p) > max_pts:
            p = p[:max_pts]
        elif len(p) < min(100, max_pts // 4):
            p = None
    if p is None:
        p = cv2.goodFeaturesToTrack(a, max_pts, 0.005, 7, mask=mask, blockSize=7)
    if p is None or len(p) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **_LK_PARAMS)
    r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **_LK_PARAMS)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((r - p)[:, 0], axis=1) < 0.3)
    return p[ok, 0], q[ok, 0]


MIN_FEATURES = 20


def _frame_list(frames, most=12):
    """[3, 4, 5, 9] -> '3-5, 9', with the rest counted after `most` runs."""
    runs = []
    for t in frames:
        if runs and t == runs[-1][1] + 1:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    text = ", ".join("%d" % a if a == b else "%d-%d" % (a, b) for a, b in runs[:most])
    return text + (" and %d more runs" % (len(runs) - most) if len(runs) > most else "")


def _warp(img, H, size, interp=cv2.INTER_CUBIC, border=cv2.BORDER_REPLICATE):
    return cv2.warpPerspective(img, H, size, flags=interp, borderMode=border)


class TrackCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompTrackCamera",
            display_name="FilmComp: Track Camera",
            search_aliases=["filmcomp", "camera track", "motion track", "stabilize", "matchmove", "camera solve"],
            category=CATEGORY,
            **REPORTING,
            description="Measures the camera move of a shot: for every frame, the transform that lines it up with a "
                        "reference frame. Tracks features outside the exclude mask (the region you replace, moving "
                        "people), then refines every frame against the reference so errors don't add up. Feed the "
                        "track to Stabilize and to Restore Camera Move.",
            inputs=[
                io.Image.Input("frames", tooltip="The shot."),
                io.Mask.Input("exclude", optional=True,
                              tooltip="Areas not to track: the region you replace, people, anything that moves on its "
                                      "own (one mask for the whole shot or one per frame)."),
                io.Combo.Input("model", options=MODELS, default=MODELS[0],
                               tooltip="homography: pans, tilts and zooms (exact for a camera turning on a tripod). "
                                       "similarity: shift, rotation and scale only. translation: shift only."),
                io.Int.Input("reference_frame", default=-1, min=-1, max=100000,
                             tooltip="Frame the others are lined up with. -1 = the frame in the middle of the camera "
                                     "path, which keeps the areas the camera never saw as small as possible."),
                io.Int.Input("exclude_grow", default=24, min=0, max=400,
                             tooltip="Grow the exclude mask by this many px before tracking."),
            ],
            outputs=[CameraTrack.Output(display_name="track", tooltip="For Stabilize, Restore Camera Move and Clean Static Area."),
                     io.String.Output(display_name="report", tooltip=REPORT_TIP)],
        )

    @classmethod
    def execute(cls, frames, model, reference_frame, exclude_grow, exclude=None) -> io.NodeOutput:
        n, Hh, Ww = frames.shape[0], frames.shape[1], frames.shape[2]
        longer = _longer(n, exclude=exclude)
        exclude = _frames(exclude, n, "Track Camera", "exclude")
        static_exclude = exclude is None or exclude.shape[0] == 1 or exclude.stride(0) == 0
        progress = _Progress((3 + (not static_exclude)) * n - 1)
        gray = _map_pool(lambda t: _gray(frames[t]), range(n), progress)

        def _make_keep(t):
            if exclude is None:
                return np.full((Hh, Ww), 255, np.uint8)
            e = exclude[min(t, exclude.shape[0] - 1)]
            if e.shape != (Hh, Ww):
                e = torch.nn.functional.interpolate(e[None, None].float(), size=(Hh, Ww), mode="bilinear")[0, 0]
            e = (e.cpu().numpy() > 0.01).astype(np.uint8)
            if exclude_grow > 0:
                if exclude_grow <= 32:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exclude_grow + 1, 2 * exclude_grow + 1))
                    e = cv2.dilate(e, k)
                else:
                    # Euclidean circle dilation in O(H*W) for very large radii.
                    e = (cv2.distanceTransform(1 - e, cv2.DIST_L2, 5) <= exclude_grow).astype(np.uint8)
            m = np.full((Hh, Ww), 255, np.uint8)
            m[e > 0] = 0
            return m

        if static_exclude:
            static_m = _make_keep(0)
            keeps = [static_m] * n
        else:
            keeps = _map_pool(_make_keep, range(n), progress)

        # 1. frame to frame, computed in parallel then chained: to_first[t] maps frame t onto frame 0
        def _step_pair(t):
            a, b = _flow_pairs(gray[t - 1], gray[t], keeps[t - 1])
            H, _ = _fit(b, a, model)                    # frame t -> frame t-1
            return H                                    # None: no fit, assume no movement

        step_mats = _map_pool(_step_pair, range(1, n), progress)
        step_failed = [t + 1 for t, H in enumerate(step_mats) if H is None]
        step_mats = [np.eye(3) if H is None else H for H in step_mats]
        to_first = [np.eye(3)]
        for H in step_mats:
            to_first.append(to_first[-1] @ H)
        # 2. reference: the frame nearest the middle of the path (of the picture center)
        c = np.array([Ww / 2, Hh / 2, 1.0])
        pos = np.array([(M @ c)[:2] / (M @ c)[2] for M in to_first])
        if reference_frame < 0 or reference_frame >= n:
            mid = (pos.min(0) + pos.max(0)) / 2
            ref = int(np.argmin(np.abs(pos - mid).max(1)))
        else:
            ref = reference_frame
        inv_ref = np.linalg.inv(to_first[ref])
        mats = [inv_ref @ M for M in to_first]          # frame t -> reference frame
        # 3. refine each frame directly against the reference in parallel (removes drift from chaining)
        ref_keep = keeps[ref]
        ref_gray = gray[ref]
        ref_pts = cv2.goodFeaturesToTrack(ref_gray, 6000, 0.005, 7, mask=ref_keep, blockSize=7)
        ref_pts_h = None
        if ref_pts is not None and len(ref_pts):
            ref_pts_h = np.concatenate([ref_pts[:, 0, :], np.ones((len(ref_pts), 1), np.float32)], axis=1).T  # [3, K]
        size = (Ww, Hh)

        def _refine_one(t):
            """(matrix, median residual px, robust inliers of the last fit, matches it was fitted on, fit failed)."""
            if t == ref:
                return np.eye(3), 0.0, -1, -1, False
            M = mats[t]
            last_a = last_b = None
            converged = False
            fit_inl, fit_n = 0, 0
            for it in range(2):
                wt = _warp(gray[t], M, size, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT)
                pts_in = None
                if ref_pts_h is not None:
                    # Keep ref points whose preimage in frame t lies at least 8 px inside the frame (matches 15x15 erode).
                    p_src = np.linalg.inv(M) @ ref_pts_h
                    z = p_src[2]
                    ok = (z > 1e-6)
                    ux = p_src[0] / np.where(ok, z, 1.0)
                    uy = p_src[1] / np.where(ok, z, 1.0)
                    ok &= (ux >= 8.0) & (ux <= Ww - 9.0) & (uy >= 8.0) & (uy <= Hh - 9.0)
                    sel = ref_pts[ok]
                    if len(sel) >= 100:
                        pts_in = sel[:3000]
                if pts_in is not None:
                    a, b = _flow_pairs(ref_gray, wt, None, pts_a=pts_in)
                else:
                    valid = _warp(np.full((Hh, Ww), 255, np.uint8), M, size, interp=cv2.INTER_NEAREST,
                                  border=cv2.BORDER_CONSTANT)
                    valid = cv2.erode(valid, np.ones((15, 15), np.uint8))
                    a, b = _flow_pairs(ref_gray, wt, cv2.bitwise_and(ref_keep, valid))
                C, inl = _fit(b, a, model)              # warped frame t -> reference
                if C is None:
                    break
                M = C @ M
                fit_inl, fit_n = inl, len(b)
                if it == 1 and len(b):
                    # Check if the 2nd refinement moved tracked points by < 0.05 px; if so, skip redundant 3rd pass.
                    bh = np.concatenate([b, np.ones((len(b), 1), np.float64)], axis=1).T
                    cb = C @ bh
                    cb = (cb[:2] / cb[2]).T
                    if float(np.linalg.norm(cb - b, axis=1).max()) < 0.05:
                        last_a, last_b, converged = a, cb, True
            if converged:
                d = np.linalg.norm(last_a - last_b, axis=1) if len(last_a) else np.zeros(1)
                return M, float(np.median(d)), fit_inl, fit_n, False
            wt = _warp(gray[t], M, size, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT)
            # Measure only where the warped frame has picture: the black border outside it would pull points off.
            valid = _warp(np.full((Hh, Ww), 255, np.uint8), M, size, interp=cv2.INTER_NEAREST,
                          border=cv2.BORDER_CONSTANT)
            valid = cv2.erode(valid, np.ones((15, 15), np.uint8))
            a, b = _flow_pairs(ref_gray, wt, cv2.bitwise_and(ref_keep, valid), pts_a=ref_pts)
            d = np.linalg.norm(a - b, axis=1) if len(a) else np.zeros(1)
            return M, float(np.median(d)), fit_inl, fit_n, fit_n == 0

        refined = _map_pool(_refine_one, range(n), progress)
        mats = [r[0] for r in refined]
        resid = [r[1] for r in refined]
        inliers = [r[2] for r in refined]
        matched = [r[3] for r in refined]
        ref_failed = {t for t in range(n) if refined[t][4]}
        mats = [M / M[2, 2] for M in mats]
        track = {"model": model, "reference": ref, "width": Ww, "height": Hh, "matrices": [M.tolist() for M in mats]}
        ox, oy, cw, ch = _margins(track, "Track Camera")
        shift = np.array([(M @ c)[:2] / (M @ c)[2] - c[:2] for M in mats])
        S = np.diag([1 / 8, 1 / 8, 1.0])
        unseen = 0.0
        for M in mats:
            v = _warp(np.ones((Hh // 8, Ww // 8), np.uint8), S @ M @ np.linalg.inv(S), (Ww // 8, Hh // 8),
                      interp=cv2.INTER_NEAREST, border=cv2.BORDER_CONSTANT)
            unseen = max(unseen, 1 - float(v.mean()))
        # Weak: too few matches agree with the fit. The share that agrees is reported but doesn't make a frame weak: on
        # film with the traffic excluded, good fits (within 1 px) go down to half, as low as fits locked onto something
        # that moves on its own
        weak = [t for t in range(n) if t != ref and t not in ref_failed and inliers[t] < MIN_FEATURES]
        good = [t for t in range(n) if t != ref and t not in weak and t not in ref_failed]
        if good:
            ratio = [inliers[t] / matched[t] for t in good]
            worst = good[int(np.argmax([resid[t] for t in good]))]
            fit_line = ("Fit to the reference: median residual %.2f px (worst frame %.2f px, frame %d); %d%% of the "
                        "tracked features agree with the fit (median, lowest %d%%, frame %d)"
                        % (float(np.median([resid[t] for t in good])), resid[worst], worst,
                           100 * float(np.median(ratio)), 100 * min(ratio), good[int(np.argmin(ratio))]))
        elif n > 1:
            fit_line = "Fit to the reference: no frame other than the reference has a reliable fit."
        else:
            fit_line = "Fit to the reference: one frame, nothing to fit."
        rep = ["Track Camera: %d frames, %s, reference frame %d" % (n, model.split(" (")[0], ref),
               "Camera path (picture center relative to the reference, px): x %+.1f to %+.1f, y %+.1f to %+.1f"
               % (shift[:, 0].min(), shift[:, 0].max(), shift[:, 1].min(), shift[:, 1].max()),
               fit_line,
               "Up to %.1f%% of the picture is unseen in the frames furthest from the reference." % (100 * unseen),
               "Every frame fits on a %dx%d stabilized canvas: margins %d px left, %d top, %d right, %d bottom. "
               "A point (x, y) of the reference frame is at (x + %d, y + %d) on it."
               % (cw, ch, ox, oy, cw - Ww - ox, ch - Hh - oy, ox, oy), *longer]
        if weak:
            rep.insert(0, "WARNING: %d of %d frames have fewer than %d features that agree with the fit (frames %s), so "
                       "their fit is unreliable and the residual below doesn't cover them. Shrink the exclude mask or "
                       "exclude_grow, or use a simpler model."
                       % (len(weak), n, MIN_FEATURES, _frame_list(weak)))
        # A frame-to-frame failure the fit to the reference then corrected is reported, but not as a failure. The
        # reference itself is exact by definition, whatever its neighbor's fit did.
        step_failed = [t for t in step_failed if t != ref]
        fixed = [t for t in step_failed if t in good]
        if fixed:
            rep.insert(rep.index(fit_line) + 1, "The frame-to-frame fit failed on frames %s; the fit to the reference "
                       "corrected them." % _frame_list(fixed))
        step_failed = [t for t in step_failed if t not in fixed]
        failed = sorted(set(step_failed) | ref_failed)
        if failed:
            why = []
            if step_failed:
                why.append("frame to frame on frames %s (no movement assumed)" % _frame_list(step_failed))
            if ref_failed:
                why.append("against the reference on frames %s (only the frame-to-frame estimate is used)"
                           % _frame_list(sorted(ref_failed)))
            rep.insert(0, "WARNING: The fit failed on %d of %d frames: %s. Too few features matched: a blank, flash "
                       "or very blurred frame, or an exclude mask that covers too much."
                       % (len(failed), n, "; ".join(why)))
        text = "\n".join(rep)
        return io.NodeOutput(track, text, ui={"text": (text,)})


# The most a frame's matrix may stretch one corner of the frame over another: the ratio of the largest to the smallest
# homogeneous w at the corners. Similarity and translation keep w = 1. The shipped clips tracked with the homography
# model reach 1.45 (a wide pan on a 2.8x wide canvas). With a 60 degree lens, 10 is a pan of about 55 degrees off the
# reference, on a canvas about 10 frames wide; past it the canvas grows without limit as a corner's w nears 0. A corner
# at or past infinity has w at or below 0 and fails too.
MAX_CORNER_STRETCH = 10.0


def _margins(track, node="Camera track"):
    """Offset (x, y) and size (w, h) of a canvas that holds every frame warped onto the reference, in multiples of 8.
    Raises a readable error if a frame's matrix sends a frame corner to or past infinity (or nearly so)."""
    W, H = track["width"], track["height"]
    corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float64).T
    lo, hi = np.zeros(2), np.array([W, H], np.float64)
    bad = []
    for t, M in enumerate(track["matrices"]):
        M = np.asarray(M, np.float64)
        if not np.isfinite(M).all():
            bad.append(t)
            continue
        with np.errstate(over="ignore", invalid="ignore"):   # a huge matrix overflows to inf, refused below
            p = M @ corners
        w = p[2] * np.sign(p[2].sum())  # a matrix and its negative are the same warp
        if not (np.isfinite(p).all() and w.min() * MAX_CORNER_STRETCH > w.max()):
            bad.append(t)
            continue
        p = p[:2] / p[2]
        lo, hi = np.minimum(lo, p.min(1)), np.maximum(hi, p.max(1))
    if bad:
        raise ValueError("%s: the camera fit on frames %s sends a corner of the frame to or past infinity, or stretches "
                         "it %d or more times as much as another corner, so no stabilized canvas can hold those "
                         "frames. Track the shot with the similarity model, or with an exclude mask that covers "
                         "everything that moves on its own." % (node, _frame_list(bad), MAX_CORNER_STRETCH))
    ox, oy = (int(np.ceil(-v / 8.0)) * 8 for v in lo)
    cw = int(np.ceil((hi[0] + ox) / 8.0)) * 8
    ch = int(np.ceil((hi[1] + oy) / 8.0)) * 8
    return ox, oy, cw, ch


def _shifted(track, t, ox, oy):
    return np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], np.float64) @ np.array(track["matrices"][t])


def _mask_np(mask, t, H, W):
    m = mask[min(t, mask.shape[0] - 1)].float()
    if m.shape != (H, W):
        m = torch.nn.functional.interpolate(m[None, None], size=(H, W), mode="bilinear")[0, 0]
    return m.cpu().numpy().astype(np.float32)


def _check(track, frames):
    if frames.shape[1] != track["height"] or frames.shape[2] != track["width"]:
        raise ValueError("Stabilize: the frames are %dx%d but the track was measured on %dx%d. Connect the frames "
                         "Track Camera measured." % (frames.shape[2], frames.shape[1], track["width"], track["height"]))
    if frames.shape[0] > len(track["matrices"]):
        raise ValueError("Stabilize: the frames have %d frames but the track only %d. Connect the frames Track "
                         "Camera measured." % (frames.shape[0], len(track["matrices"])))


class Stabilize(io.ComfyNode):
    MASK_MODES = ["all frames combined", "per frame"]
    CANVAS = ["add margins so every frame fits", "same size as the frames"]

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompStabilize",
            display_name="FilmComp: Stabilize",
            search_aliases=["filmcomp", "stabilize", "steady", "remove camera shake", "gate weave"],
            category=CATEGORY,
            **REPORTING,
            description="Warps frames onto the track's reference frame so the camera holds still. By default the "
                        "canvas gets margins so that every frame fits whole: nothing a frame shows is cut off, so "
                        "Restore Camera Move can bring every pixel back. Areas the camera didn't see in a frame are "
                        "filled from the nearest edge; mark_unseen adds them to the mask so a model regenerates them. "
                        "offset_x/offset_y say where the reference frame sits on the canvas (add them to a box you "
                        "drew on the frame).",
            inputs=[
                io.Image.Input("frames", tooltip="The shot the track was measured on."),
                CameraTrack.Input("track", tooltip="From Track Camera."),
                io.Mask.Input("mask", optional=True,
                              tooltip="A mask in the shot's own frame (one or one per frame), e.g. the region to "
                                      "regenerate. It is warped the same way."),
                io.Combo.Input("mask_mode", options=cls.MASK_MODES, default=cls.MASK_MODES[0],
                               tooltip="all frames combined: one mask that covers the warped mask of every frame "
                                       "(for a model that takes one region for the whole shot). per frame: one "
                                       "warped mask per frame."),
                io.Boolean.Input("mark_unseen", default=True,
                                 tooltip="Add the areas the camera didn't see to the mask, at full strength."),
                io.Combo.Input("canvas", options=cls.CANVAS, default=cls.CANVAS[0],
                               tooltip="add margins: a canvas big enough for every frame (needed when the region "
                                       "reaches the edge of the picture). same size: the reference frame only; the "
                                       "parts of other frames that fall outside it are lost."),
            ],
            outputs=[io.Image.Output(display_name="frames", tooltip="The shot held still on the canvas."),
                     io.Mask.Output(display_name="mask", tooltip="The mask input warped onto the canvas (all frames "
                                                                 "combined or per frame, see mask_mode)."),
                     io.Mask.Output(display_name="unseen", tooltip="Per frame, where the canvas is outside the picture (1 = no picture there)."),
                     io.Int.Output(display_name="offset_x", tooltip="Where the original frame's left edge sits on the canvas: add it to an x of the original frame."),
                     io.Int.Output(display_name="offset_y", tooltip="Where the original frame's top edge sits on the canvas: add it to a y of the original frame.")],
        )

    @classmethod
    def execute(cls, frames, track, mask_mode, mark_unseen, canvas=CANVAS[0], mask=None) -> io.NodeOutput:
        _check(track, frames)
        n, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        longer = _longer(n, mask=mask)
        mask = _frames(mask, n, "Stabilize", "mask")
        ox, oy, CW, CH = _margins(track, "Stabilize") if canvas == cls.CANVAS[0] else (0, 0, W, H)
        out = torch.empty((n, CH, CW, frames.shape[3]), dtype=frames.dtype)
        unseen = np.empty((n, CH, CW), dtype=np.float32)
        m_arr = np.empty((n, CH, CW), dtype=np.float32) if mask is not None else None
        ones = np.ones((H, W), np.float32)
        static_mask_np = (_mask_np(mask, 0, H, W)
                          if mask is not None and (mask.shape[0] == 1 or mask.stride(0) == 0) else None)

        def _stab_one(t):
            M = _shifted(track, t, ox, oy)
            img = frames[t].cpu().numpy()
            w_img = _warp(img, M, (CW, CH))
            np.clip(w_img, 0, 1, out=w_img)
            out[t] = torch.from_numpy(w_img)
            seen = _warp(ones, M, (CW, CH), interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT)
            np.subtract(1.0, seen, out=seen)
            np.clip(seen, 0, 1, out=unseen[t])
            if m_arr is not None:
                m_src = static_mask_np if static_mask_np is not None else _mask_np(mask, t, H, W)
                m_arr[t] = _warp(m_src, M, (CW, CH), interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT)

        _map_pool(_stab_one, range(n), _Progress(n))
        m = m_arr if m_arr is not None else np.zeros_like(unseen)
        if mask_mode == cls.MASK_MODES[0]:
            m = m.max(0, keepdims=True)
            if mark_unseen:
                m = np.maximum(m, (unseen.max(0, keepdims=True) > 0.001).astype(np.float32))
        elif mark_unseen:
            m = np.maximum(m, (unseen > 0.001).astype(np.float32))
        info = ("%d frames on a %dx%d canvas; the original frame sits at offset (%d, %d). %.1f%% of the canvas is "
                "outside the picture in at least one frame." % (n, CW, CH, ox, oy, 100.0 * float(unseen.max(0).mean())))
        return io.NodeOutput(out, torch.from_numpy(np.clip(m, 0, 1)), torch.from_numpy(unseen), ox, oy,
                             ui=ui.PreviewText("\n".join([info, *longer])))


class RestoreCameraMove(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompRestoreCameraMove",
            display_name="FilmComp: Restore Camera Move",
            search_aliases=["filmcomp", "destabilize", "unstabilize", "restore camera", "matchmove"],
            category=CATEGORY,
            description="Warps stabilized frames back with the same track, so they move exactly like the original "
                        "shot again. Use it on the result of whatever you did on the stabilized frames (with or "
                        "without margins). If a generated insert already moves, connect its own render_track "
                        "to replace that motion with the source move in a single resampling pass.",
            inputs=[
                io.Image.Input("frames", tooltip="Stabilized frames, or the moving render when render_track is connected."),
                CameraTrack.Input("track", tooltip="The same track that stabilized the frames."),
                io.Mask.Input("mask", optional=True, tooltip="Mask in the input frames' coordinates (one or per frame)."),
                CameraTrack.Input("render_track", optional=True,
                                  tooltip="Track measured on the moving render. Set both tracks to the same explicit "
                                          "reference frame where the insert lines up. Track rigid features only."),
            ],
            outputs=[io.Image.Output(display_name="frames", tooltip="The frames with the camera move put back."),
                     io.Mask.Output(display_name="mask", tooltip="The mask input moved back with the camera.")],
        )

    @classmethod
    def execute(cls, frames, track, mask=None, render_track=None) -> io.NodeOutput:
        n, CH, CW = frames.shape[0], frames.shape[1], frames.shape[2]
        mask = _frames(mask, n, "Restore Camera Move", "mask")
        W, H = track["width"], track["height"]
        if render_track is not None:
            if (render_track["width"], render_track["height"]) != (CW, CH):
                raise ValueError("Restore Camera Move: render_track must match the moving render's dimensions.")
            if render_track["reference"] != track["reference"]:
                raise ValueError("Restore Camera Move: set the same reference_frame on both Track Camera nodes.")
            if n > len(render_track["matrices"]):
                raise ValueError("Restore Camera Move: render_track is shorter than the render.")
        ox, oy, mw, mh = _margins(track, "Restore Camera Move")
        if (CW, CH) == (W, H):
            ox = oy = 0
        elif (CW, CH) != (mw, mh):
            raise ValueError("Restore Camera Move: the frames are %dx%d; this track's stabilized canvas is %dx%d (or "
                             "%dx%d without margins). Connect frames made on Stabilize's output with the same track."
                             % (CW, CH, mw, mh, W, H))
        if n > len(track["matrices"]):
            raise ValueError("Restore Camera Move: the frames have %d frames but the track only %d. Use the track "
                             "of the shot these frames came from." % (n, len(track["matrices"])))
        out = torch.empty((n, H, W, frames.shape[3]), dtype=frames.dtype)
        m_arr = np.empty((n, H, W), dtype=np.float32) if mask is not None else None
        static_mask_np = (_mask_np(mask, 0, CH, CW)
                          if mask is not None and (mask.shape[0] == 1 or mask.stride(0) == 0) else None)

        def _restore_one(t):
            Mi = np.linalg.inv(_shifted(track, t, ox, oy))
            if render_track is not None:
                # Render -> common reference -> source. Resample the pixels and matte only once.
                Mi = Mi @ np.asarray(render_track["matrices"][t])
            w_img = _warp(frames[t].cpu().numpy(), Mi, (W, H))
            np.clip(w_img, 0, 1, out=w_img)
            out[t] = torch.from_numpy(w_img)
            if m_arr is not None:
                m_src = static_mask_np if static_mask_np is not None else _mask_np(mask, t, CH, CW)
                m_arr[t] = _warp(m_src, Mi, (W, H), interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT)

        _map_pool(_restore_one, range(n), _Progress(n))
        if m_arr is not None:
            np.clip(m_arr, 0, 1, out=m_arr)
            m = torch.from_numpy(m_arr)
        else:
            m = torch.zeros((n, H, W))
        return io.NodeOutput(out, m)


def _pixel_scale(sx, sy):
    # OpenCV resize maps pixel centers, including the half-pixel offset.
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], np.float64)


def _native_frame(plate, finished, coverage, transform, detail=None):
    """Finished is already back in camera space. Masks and crop positions are still stabilized."""
    h, w = plate.shape[:2]
    # The proxy composite already contains its edge blend. Feather outside it, not through it twice.
    support = cv2.dilate((coverage > 0.002).astype(np.float32), np.ones((5, 5), np.uint8))
    support = cv2.GaussianBlur(support, (5, 5), 1)
    alpha = None
    sigma = 0.0
    if detail is not None:
        crop, mask, x, y, bw, bh = detail
        mh, mw = mask.shape
        # Exact distance to outside of the [y:y+bh, x:x+bw] rectangle (matches cv2.distanceTransform(DIST_L2, 3)).
        alpha = np.zeros_like(mask, dtype=np.float32)
        if bh > 0 and bw > 0:
            dy = np.full(bh, np.inf, dtype=np.float32)
            if y > 0:
                dy = np.minimum(dy, np.arange(1, bh + 1, dtype=np.float32))
            if y + bh < mh:
                dy = np.minimum(dy, np.arange(bh, 0, -1, dtype=np.float32))
            dx = np.full(bw, np.inf, dtype=np.float32)
            if x > 0:
                dx = np.minimum(dx, np.arange(1, bw + 1, dtype=np.float32))
            if x + bw < mw:
                dx = np.minimum(dx, np.arange(bw, 0, -1, dtype=np.float32))
            safe = np.minimum(dy[:, None], dx[None, :])
            alpha[y:y + bh, x:x + bw] = mask[y:y + bh, x:x + bw] * np.clip((safe - 1.0) / 4.0, 0.0, 1.0)
        support = np.maximum(support, alpha)
        sigma = 1.5 * w / finished.shape[1]

    # Bound work to the output ROI where support is non-zero; everywhere else the native plate is untouched.
    row_any = np.any(support > 0, axis=1)
    if not row_any.any():
        return (np.repeat(plate, 3, axis=2) if plate.ndim == 3 and plate.shape[2] == 1 else plate.copy())
    sy0 = int(np.argmax(row_any))
    sy1 = len(row_any) - int(np.argmax(row_any[::-1]))
    col_any = np.any(support[sy0:sy1] > 0, axis=0)
    sx0 = int(np.argmax(col_any))
    sx1 = len(col_any) - int(np.argmax(col_any[::-1]))
    corners = np.array([[sx0 - 1, sy0 - 1, 1.0], [sx1 + 1, sy0 - 1, 1.0],
                        [sx0 - 1, sy1 + 1, 1.0], [sx1 + 1, sy1 + 1, 1.0]], np.float64).T
    p = transform @ corners
    if np.all(p[2] > 1e-6):
        pts = p[:2] / p[2]
        pad = int(math.ceil(4 * sigma)) + 8
        ox0 = max(0, int(math.floor(pts[0].min())) - pad)
        oy0 = max(0, int(math.floor(pts[1].min())) - pad)
        ox1 = min(w, int(math.ceil(pts[0].max())) + pad)
        oy1 = min(h, int(math.ceil(pts[1].max())) + pad)
    else:
        ox0, oy0, ox1, oy1 = 0, 0, w, h

    rw, rh = ox1 - ox0, oy1 - oy0
    if rw <= 0 or rh <= 0:
        return (np.repeat(plate, 3, axis=2) if plate.ndim == 3 and plate.shape[2] == 1 else plate.copy())

    full = (rw * rh >= 0.7 * w * h) or (ox0 == 0 and oy0 == 0 and ox1 == w and oy1 == h)
    if full:
        ox0, oy0, ox1, oy1, rw, rh = 0, 0, w, h, w, h
        t_roi = transform
        rgb = cv2.resize(finished, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        shift = np.array([[1.0, 0.0, -ox0], [0.0, 1.0, -oy0], [0.0, 0.0, 1.0]], np.float64)
        t_roi = shift @ transform
        sx, sy = w / finished.shape[1], h / finished.shape[0]
        m_fin = np.array([[sx, 0.0, (sx - 1.0) / 2.0 - ox0], [0.0, sy, (sy - 1.0) / 2.0 - oy0]], np.float64)
        rgb = cv2.warpAffine(finished, m_fin, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if detail is not None and alpha.any():
        crop, _, x, y, bw, bh = detail
        # Downsample from the actual render to delivery density before the final subpixel warp.
        cw = min(crop.shape[1], round(bw * w / finished.shape[1]))
        ch = min(crop.shape[0], round(bh * h / finished.shape[0]))
        tile = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        place = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]]) @ _pixel_scale(bw / cw, bh / ch)
        face = _warp(tile, t_roi @ place, (rw, rh))
        # Keep the finished grade and illumination, replacing only fine structure inside the matte.
        delta = face - rgb
        fine = delta - cv2.GaussianBlur(delta, (0, 0), sigma)
        rgb += fine * _warp(alpha, t_roi, (rw, rh), cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)[..., None]

    mix = _warp(support, t_roi, (rw, rh), cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)[..., None]
    if full:
        res = plate + mix * (rgb - plate)
        return np.clip(res, 0, 1, out=res)
    out = np.repeat(plate, 3, axis=2) if plate.ndim == 3 and plate.shape[2] == 1 else plate.copy()
    sub = plate[oy0:oy1, ox0:ox1]
    blended = sub + mix * (rgb - sub)
    np.clip(blended, 0, 1, out=blended)
    out[oy0:oy1, ox0:ox1] = blended
    return out


class CompositeToPlate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FilmCompCompositeToPlate",
            display_name="FilmComp: Composite to Source Resolution",
            search_aliases=["filmcomp", "full resolution", "native resolution", "4k", "proxy to source", "conform"],
            category=CATEGORY,
            description="Put a finished proxy replacement onto its full-resolution source. Optionally restore "
                        "fine detail directly from a tracked render before it was reduced to proxy size.",
            inputs=[
                io.Image.Input("plate", tooltip="Original full-size film, same frame range and framing as the proxy."),
                io.Image.Input("finished", tooltip="Finished proxy after Restore Camera Move."),
                CameraTrack.Input("track", tooltip="The track used to stabilize the proxy."),
                io.Mask.Input("coverage", tooltip="Stabilized replacement and cleanup coverage, including any ground edits."),
                io.Image.Input("crop", optional=True, lazy=True, tooltip="Decoded high-resolution crop before Paste Crop."),
                io.String.Input("box", optional=True, lazy=True, force_input=True, tooltip="Tracking box used by Paste Crop."),
                io.Mask.Input("detail_mask", optional=True, lazy=True, tooltip="Final stabilized paste mask, including holdouts."),
                io.Boolean.Input("use_detail", default=True, optional=True, tooltip="Disable to skip the crop branch."),
            ],
            outputs=[io.Image.Output(display_name="frames", tooltip="The full-size film with the finished area on it.")],
        )

    @classmethod
    def check_lazy_status(cls, use_detail=True, **kwargs):
        return [name for name in ("crop", "box", "detail_mask") if kwargs.get(name) is None] if use_detail else []

    @classmethod
    def execute(cls, plate, finished, track, coverage, crop=None, box=None, detail_mask=None, use_detail=True):
        from .crop import _parse_box

        n, h, w = plate.shape[:3]
        pw, ph = track["width"], track["height"]
        if finished.shape[:3] != (n, ph, pw) or n > len(track["matrices"]):
            raise ValueError("Composite to Source Resolution: finished frames must match the track and plate length.")
        if min(w, h) < 1 or w < pw or h < ph or abs(w * ph - h * pw) > max(w, h):
            raise ValueError("Composite to Source Resolution: use the same framing and aspect ratio as the proxy.")
        ox, oy, mw, mh = _margins(track, "Composite to Source Resolution")
        if coverage.shape[1:] == (ph, pw):
            ox = oy = 0
        elif coverage.shape[1:] != (mh, mw):
            raise ValueError("Composite to Source Resolution: coverage must be on the stabilized canvas.")
        if len(coverage) not in (1, n):
            raise ValueError("Composite to Source Resolution: supply one coverage mask or one per frame.")
        if not use_detail:
            crop = box = detail_mask = None
        if any(v is not None for v in (crop, box, detail_mask)):
            if any(v is None for v in (crop, box, detail_mask)):
                raise ValueError("Composite to Source Resolution: connect crop, box and detail_mask together.")
            b = _parse_box(box, "Composite to Source Resolution")
            if (len(crop) < n or len(b["xy"]) != n or detail_mask.shape != (n, *coverage.shape[1:])
                    or (b.get("H"), b.get("W")) != tuple(coverage.shape[1:])):
                raise ValueError("Composite to Source Resolution: crop, box and masks must cover the same shot.")
        scale = _pixel_scale(w / pw, h / ph)
        out = torch.empty((n, h, w, 3), dtype=plate.dtype, device="cpu")

        def _do_frame(t):
            transform = scale @ np.linalg.inv(_shifted(track, t, ox, oy))
            detail = None
            if crop is not None:
                detail = (crop[t, ..., :3].float().cpu().numpy(), detail_mask[t].float().cpu().numpy(),
                          *b["xy"][t], b["w"], b["h"])
            frame = _native_frame(plate[t, ..., :3].float().cpu().numpy(), finished[t, ..., :3].float().cpu().numpy(),
                                  coverage[t % len(coverage)].float().cpu().numpy(), transform, detail)
            out[t] = torch.from_numpy(frame)

        _map_pool(_do_frame, range(n), _Progress(n))
        return io.NodeOutput(out)


NODES = [TrackCamera, Stabilize, RestoreCameraMove, CompositeToPlate]
