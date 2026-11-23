"""Rendering of the transition variants (spec Stage 3-5).

Frame-boundary contract: the A segment ends with frame ``frame_index_a_last`` (the
*last included* A frame) and the B segment starts with ``frame_index_b_first`` (the
*first included* B frame). Hard-cut variants contain no blended or black frames.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import framing
from . import geometry as G
from . import media
from .camera_path import release_path


@dataclass
class Segments:
    a_frames: np.ndarray  # (na,H,W,3) full-res native A frames (segment)
    b_frames: np.ndarray  # (nb,h,w,3) full-res native B frames (segment)
    a_after: np.ndarray   # A frames after the cut (for reveal), may be empty
    base_a: np.ndarray    # native A -> canvas
    base_b: np.ndarray    # native B -> canvas
    b_wh: tuple
    a_range: tuple
    b_range: tuple


def read_active(path, fps, crop, start, end) -> np.ndarray:
    """Full-resolution CFR frames [start, end) cropped to the active picture."""
    info = media.probe(path)
    fr = media.read_frames(path, fps, (info.width, info.height), start, end)
    return np.ascontiguousarray(framing.apply_crop(fr, crop))


def load_segments(cfg, cut, geom, after_frames: int = 0, a_range=None, b_range=None, a_shot_end=None) -> Segments:
    """geom: dict(crop_a, crop_b, plan) from PairAnalysis. ``after_frames`` A frames after
    the cut (only used *behind* B during shape_reveal) never cross A's shot end."""
    fps = cfg.edit.output_fps
    canvas = geom["plan"].canvas_wh
    a0, a1 = a_range or cut.segment_a
    b0, b1 = b_range or cut.segment_b
    if a_shot_end is not None:
        after_frames = max(0, min(after_frames, a_shot_end - a1))
    A = read_active(cfg.video_a, fps, geom["crop_a"], a0, a1 + after_frames)
    B = read_active(cfg.video_b, fps, geom["crop_b"], b0, b1)
    na = min(len(A), a1 - a0)
    a_wh = (A.shape[2], A.shape[1])
    b_wh = (B.shape[2], B.shape[1])
    return Segments(a_frames=A[:na], b_frames=B, a_after=A[na:], base_a=G.cover_fit(a_wh, canvas),
                    base_b=G.cover_fit(b_wh, canvas), b_wh=b_wh,
                    a_range=(a0, a0 + na), b_range=(b0, b0 + len(B)))


def warp(frame: np.ndarray, M: np.ndarray, canvas) -> np.ndarray:
    W, H = canvas
    s = math.exp(G.SimParams.of(M).log_s)
    interp = cv2.INTER_AREA if s < 0.75 else cv2.INTER_CUBIC
    if interp == cv2.INTER_AREA:
        # warpAffine does not support INTER_AREA; pre-shrink then warp
        f = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        M = G.compose(M, G.similarity(-math.log(s)))
        frame, interp = f, cv2.INTER_LINEAR
    # coverage is guaranteed by the geometry checks (pixel-centre convention); REPLICATE only affects the
    # half-pixel rim that interpolation kernels read past the last source pixel centre.
    return cv2.warpAffine(frame, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def push_matrix(canvas, z: float) -> np.ndarray:
    """Shared push-in zoom about the canvas centre (same centre as Aligner.push_needed)."""
    return G.similarity_about(((canvas[0] - 1) / 2.0, (canvas[1] - 1) / 2.0), math.log(max(z, 1.0)))


def a_transforms(seg: Segments, cut, style: str, cfg, canvas):
    """A keeps its framing except for the optional push-in ramp ("zoom then cut")."""
    na = len(seg.a_frames)
    z = float(getattr(cut, "push_in", 1.0) or 1.0)
    if style in ("hard_cut", "raw_concat") or z <= 1.0 + 1e-6:
        return [G.identity()] * na, [1.0] * na
    n = max(1, min(na, int(round(cfg.edit.push_in_s * cfg.edit.output_fps))))
    zs = [1.0] * (na - n) + [math.exp(G.smootherstep((k + 1) / n) * math.log(z)) for k in range(n)]
    return [push_matrix(canvas, zk) for zk in zs], zs


def b_transforms(seg: Segments, cut, style: str, cfg, canvas, pivot=None):
    nb = len(seg.b_frames)
    R = G.compose(push_matrix(canvas, float(getattr(cut, "push_in", 1.0) or 1.0)), np.asarray(cut.transform_b_to_a))
    if style in ("hard_cut", "raw_concat"):
        return [G.identity()] * nb, None
    if style == "aligned_hard_cut":
        return [R] * nb, None
    hold = int(round(cfg.edit.hold_s * cfg.edit.output_fps))
    rel = int(round(cfg.edit.release_duration_s * cfg.edit.output_fps))
    rel = max(1, min(rel, nb - hold))  # shorten the release if B's shot ends early
    Rs, log = release_path(R, nb, hold, rel, seg.base_b, seg.b_wh, canvas, pivot, cfg.edit.easing)
    log["hold_frames"], log["release_frames"] = hold, rel
    log["release_shortened"] = rel < int(round(cfg.edit.release_duration_s * cfg.edit.output_fps))
    log["release_below_minimum"] = rel < int(round(cfg.edit.min_release_s * cfg.edit.output_fps))
    return Rs, log


def render(cfg, cut, seg: Segments, style: str, out_path: str, plan, pivot=None, a_mask_canvas=None) -> dict:
    """Render one variant into the canvas, letterboxed into the output frame per ``plan``.
    Returns metadata (frame counts, boundary indices, path log)."""
    e = cfg.edit
    canvas = plan.canvas_wh
    Rs, log = b_transforms(seg, cut, style, cfg, canvas, pivot)
    Ps, zs = a_transforms(seg, cut, style, cfg, canvas)
    A_out = [warp(f, G.compose(P, seg.base_a), canvas) for f, P in zip(seg.a_frames, Ps)]
    B_out = [warp(f, G.compose(Rk, seg.base_b), canvas) for f, Rk in zip(seg.b_frames, Rs)]
    frames: list[np.ndarray]
    meta = {"style": style, "n_a": len(A_out), "n_b": len(B_out)}
    boundary = len(A_out)
    if style == "dissolve":
        d = max(0, min(e.dissolve_frames, len(A_out) - 1, len(B_out) - 1))
        out = A_out[:-d] if d > 0 else list(A_out)
        for k in range(d):
            a = (k + 1) / (d + 1)
            out.append(cv2.addWeighted(A_out[len(A_out) - d + k], 1 - a, B_out[k], a, 0))
        out += B_out[d:]
        frames = out
        boundary = len(A_out) - d  # first output frame that contains B's first frame
        meta["dissolve_frames"] = d
        meta["dissolve_output_range"] = [len(A_out) - d, len(A_out)]
    elif style == "shape_reveal":
        n = max(2, min(int(round(e.reveal_duration_s * e.output_fps)), len(B_out)))  # always completes
        A_after = [warp(f, G.compose(Ps[-1], seg.base_a), canvas) for f in seg.a_after]
        frames = list(A_out)
        W, H = canvas
        cx, cy = pivot if pivot is not None else ((W - 1) / 2, (H - 1) / 2)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        if a_mask_canvas is not None:
            m0 = cv2.resize(a_mask_canvas.astype(np.float32), (W, H))
            if zs and zs[-1] > 1.0 + 1e-6:  # the mask must follow A's push-in, like the picture
                m0 = cv2.warpAffine(m0, push_matrix(canvas, zs[-1]), (W, H), flags=cv2.INTER_LINEAR)
            dist_in = cv2.distanceTransform(((m0 <= 0.5) * 255).astype(np.uint8), cv2.DIST_L2, 5)
            r_full = float(dist_in.max())
        else:
            dist_in = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2) * math.hypot(W, H)
            r_full = float(dist_in.max())
        feather = 0.03 * math.hypot(W, H)
        for k, bf in enumerate(B_out):
            if k < n:
                u = G.smootherstep((k + 1) / n)
                r = u * (r_full + feather)
                alpha = np.clip((r - dist_in) / feather, 0, 1)[..., None]
                af = A_after[k] if k < len(A_after) else (A_after[-1] if A_after else A_out[-1])  # hold last in-shot A
                frames.append((alpha * bf + (1 - alpha) * af).astype(np.uint8))
            else:
                frames.append(bf)
        meta["reveal_frames"] = n
        meta["reveal_shape"] = "anchor_mask" if a_mask_canvas is not None else "ellipse"
        meta["a_frames_behind_reveal"] = [seg.a_range[1], seg.a_range[1] + min(len(A_after), n)]
    else:
        frames = A_out + B_out
    with media.VideoWriter(out_path, plan.output_wh, e.output_fps, crf=e.crf) as wr:
        for f in frames:
            wr.write(framing.place(f, plan))
    meta.update({"path": out_path, "n_frames": len(frames), "boundary_output_index": boundary,
                 "a_source_frames": list(seg.a_range), "b_source_frames": list(seg.b_range)})
    if log is not None:
        meta["path_log"] = log
    meta["a_push_in"] = zs
    meta["_Rs"] = Rs
    return meta
