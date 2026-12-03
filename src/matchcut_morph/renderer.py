"""End-to-end object-centric morph renderer.

    decode -> shot-safe overlap timeline -> masks into one canvas -> subject alignment
    -> anchor correspondence (once) -> within-clip tracking -> fixed mesh + validation
    -> clean plates -> pair-level mode decision (fallbacks) -> render all variants
    -> diagnostics + report

All variants share the same decoded frames, masks, tracks, mesh and plates, and the
same camera path, so they are directly comparable.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G
from . import media
from .camera_path import release_path
from .warp import warp as warp_frame
from .shots import detect_shots, shot_of
from . import alignment as AL
from . import background as BG
from . import compositor as CP
from . import correspondence as CR
from . import masks as MK
from . import overlay as OV
from . import mesh as MS
from . import tracking as TR
from .config import MorphConfig
from .easing import Curve, smootherstep, smoothstep
from .foreground import rigid_layer, warp_foreground
from .timing import build_overlap_timeline

VARIANT_FILES = {
    "short_dissolve": "background_dissolve.mp4",
    "snap": "background_snap.mp4",
    "object_reveal": "object_reveal.mp4",
    "aligned_hard_cut": "aligned_hard_cut.mp4",
    "full_dissolve": "full_dissolve.mp4",
}
MORPH_MODES = ("short_dissolve", "snap", "object_reveal")


@dataclass
class Clip:
    info: media.VideoInfo
    frames: dict[int, np.ndarray]      # absolute frame index -> source RGB uint8
    n_total: int
    base: np.ndarray = None            # source -> canvas cover fit
    wh: tuple[int, int] = (0, 0)


@dataclass
class Ctx:
    cfg: MorphConfig
    out: Path
    fps: float
    canvas: tuple[int, int]
    A: Clip = None
    B: Clip = None
    tl: object = None
    align: AL.Alignment = None
    C_a: np.ndarray = None             # A source -> canvas during the overlap
    C_b: np.ndarray = None
    win_a: list[int] = field(default_factory=list)
    win_b: list[int] = field(default_factory=list)
    fa: np.ndarray = None              # canvas window frames (uint8)
    fb: np.ndarray = None
    fa_fg: np.ndarray = None           # same with burned-in overlays inpainted (analysis / subject layers)
    fb_fg: np.ndarray = None
    ov_a: np.ndarray = None            # screen-fixed overlay masks (canvas)
    ov_b: np.ndarray = None
    ma: np.ndarray = None              # canvas window masks (float)
    mb: np.ndarray = None
    lm: CR.LandmarkSet = None
    mesh: MS.Mesh = None
    tr_a: TR.PointTracks = None
    tr_b: TR.PointTracks = None
    plates_a: BG.Plates = None
    plates_b: BG.Plates = None
    report: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    fg_mode: str = "object_morph"      # object_morph | aligned_subject_dissolve | none
    pair_fallback: str | None = None   # aligned_hard_cut | hard_cut
    fallback_reasons: list[str] = field(default_factory=list)
    keyframes: dict = field(default_factory=dict)
    keyframe_label: str = "morph"
    preview: list = field(default_factory=list)
    invalid_tris: dict = field(default_factory=dict)


# ------------------------------------------------------------------ decoding
def _decode(path: str, fps: float, start: int, end: int | None, keep_last: int | None = None):
    """Decode frames [start, end) at the work fps; if ``keep_last``, decode the whole stream and keep
    only the last ``keep_last`` frames. Returns ({abs idx: frame}, total decoded count)."""
    info = media.probe(path)
    if keep_last:
        buf = deque(maxlen=keep_last)
        n = 0
        for i, f in media.iter_frames(path, fps, (info.width, info.height)):
            buf.append((i, f.copy()))
            n = i + 1
        return dict(buf), n
    out = {}
    n = 0
    for i, f in media.iter_frames(path, fps, (info.width, info.height), start_frame=start, end_frame=end):
        out[i] = f.copy()
        n = i + 1
    return out, n


def _count_frames(path: str, fps: float) -> int:
    info = media.probe(path)
    n = 0
    for i, _ in media.iter_frames(path, fps, (16, max(2, int(round(16 * info.height / info.width / 2)) * 2))):
        n = i + 1
    return n


def _shot_range(frames: dict[int, np.ndarray], anchor: int) -> tuple[int, int]:
    idx = sorted(frames)
    small = np.stack([cv2.resize(frames[i], (96, max(2, int(96 * frames[i].shape[0] / frames[i].shape[1]))),
                                 interpolation=cv2.INTER_AREA) for i in idx])
    shots = detect_shots(small, min_shot_frames=4)
    s, e = shot_of(shots, idx.index(anchor))
    return idx[s], idx[e - 1] + 1


def _work_index_of_source_frame(path: str, info, fps: float, frame: int) -> tuple[int, float]:
    """Work-timeline index (at ``fps``) that shows source frame ``frame`` (0-based, native rate).

    Frame-rate conversion makes ``round(frame / src_fps * fps)`` land on a neighbouring source frame
    about half the time, so the candidates around the nominal index are compared with the decoded
    source frame and the identical one is used. Returns (index, mean abs difference)."""
    if abs(info.fps - fps) < 1e-6:
        return frame, 0.0
    k0 = int(math.ceil(frame * fps / info.fps - 1e-9))
    ref = next((f for _, f in media.iter_frames(path, info.fps, start_frame=frame, end_frame=frame + 1)), None)
    if ref is None:
        return k0, float("inf")
    ref = ref.astype(np.int16)
    best = (k0, float("inf"))
    for k, f in media.iter_frames(path, fps, start_frame=max(0, k0 - 2), end_frame=k0 + 3):
        d = float(np.abs(f.astype(np.int16) - ref).mean())
        if d < best[1] - 1e-9 or (abs(d - best[1]) < 1e-9 and abs(k - k0) < abs(best[0] - k0)):
            best = (k, d)
    return best


# ------------------------------------------------------------------ stages
def _load_inputs(ctx: Ctx):
    cfg, e = ctx.cfg, ctx.cfg.edit
    ia, ib = media.probe(cfg.video_a), media.probe(cfg.video_b)
    ctx.fps = float(e.output_fps or ia.fps)
    fps = ctx.fps
    W, H = (e.output_width, e.output_height) if e.output_width else (ia.width - ia.width % 2, ia.height - ia.height % 2)
    ctx.canvas = (int(W), int(H))
    nmax = int(round(e.morph_duration_s * fps)) + 1
    # frames held in memory: the overlap, the plate windows and a requested pure segment (which is
    # kept inside its shot). Whole-clip pure segments (the default) are streamed at render time.
    pre = 0 if e.pre_a_s is None else int(round(e.pre_a_s * fps))
    post = 0 if e.post_b_s is None else int(round(e.post_b_s * fps))
    plate = int(round(e.plate_window_s * fps))
    span_before = pre + nmax + plate + 2
    if cfg.anchor_time_a_s is None and cfg.anchor_frame_a is None:
        fa, na = _decode(cfg.video_a, fps, 0, None, keep_last=span_before)
        aA = na - 1
    else:
        if cfg.anchor_frame_a is not None:
            aA, d = _work_index_of_source_frame(cfg.video_a, ia, fps, cfg.anchor_frame_a)
            if d > 2.0:
                ctx.warnings.append(f"anchor_frame_a={cfg.anchor_frame_a}: no exact work frame (diff {d:.1f})")
        else:
            aA = int(round(cfg.anchor_time_a_s * fps))
        span_after = int(math.ceil(nmax * max(e.rate_a, e.rate_b))) + plate + 2
        fa, na = _decode(cfg.video_a, fps, max(0, aA - span_before - nmax), aA + span_after)
        if na <= aA:
            ctx.warnings.append(f"A's anchor maps to frame {aA} but A has {na} frames; using its last frame")
            aA = na - 1
    if cfg.anchor_frame_b is not None:
        aB, d = _work_index_of_source_frame(cfg.video_b, ib, fps, cfg.anchor_frame_b)
        if d > 2.0:
            ctx.warnings.append(f"anchor_frame_b={cfg.anchor_frame_b}: no exact work frame (diff {d:.1f})")
    else:
        aB = int(round(cfg.anchor_time_b_s * fps))
    nb_span = int(math.ceil(nmax * max(e.rate_a, e.rate_b))) + 2
    b_end = aB + nb_span + post + plate + 2
    fb, nb = _decode(cfg.video_b, fps, max(0, aB - nb_span - plate), b_end)
    if e.post_b_s is None and nb >= b_end:
        nb = _count_frames(cfg.video_b, fps)                # B plays to its end (streamed when rendering)
    if nb <= aB:
        ctx.warnings.append(f"B's anchor maps to frame {aB} but B has {nb} frames; using its last frame")
        aB = nb - 1
    if not fa or not fb or aA not in fa or aB not in fb:
        raise media.MediaError("could not decode the anchor frames")
    ctx.A = Clip(ia, fa, na, G.cover_fit((ia.width, ia.height), ctx.canvas), (ia.width, ia.height))
    ctx.B = Clip(ib, fb, nb, G.cover_fit((ib.width, ib.height), ctx.canvas), (ib.width, ib.height))
    sa = _shot_range(fa, aA)
    sb = _shot_range(fb, aB)
    ctx.tl = build_overlap_timeline(fps, na, nb, aA, aB, e, shot_a=sa, shot_b=sb)
    ctx.warnings += ctx.tl.warnings
    ctx.report["shots"] = {"a_shot": list(sa), "b_shot": list(sb)}
    ctx.report["inputs"] = {"video_a": ia.to_dict(), "video_b": ib.to_dict(), "anchor_frame_a": aA, "anchor_frame_b": aB,
                            "anchor_a_is_last_frame": aA == na - 1, "work_fps": fps, "canvas_wh": list(ctx.canvas)}


def _src_mask_to_canvas(m: np.ndarray, M: np.ndarray, canvas) -> np.ndarray:
    W, H = canvas
    return np.clip(cv2.warpAffine(m.astype(np.float32), M[:2], (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0, 1)


def _align(ctx: Ctx) -> tuple[np.ndarray | None, np.ndarray | None]:
    cfg, e = ctx.cfg, ctx.cfg.edit
    A, B, tl = ctx.A, ctx.B, ctx.tl
    masks = {}
    for side, clip, p in (("a", A, cfg.mask_a), ("b", B, cfg.mask_b)):
        if p is None:
            masks[side] = None
            continue
        try:
            masks[side] = MK.load_mask(p, clip.wh)
            MK.check_usable(masks[side], f"mask_{side}")
            masks[side], n_rm, frac_rm = MK.drop_fragments(masks[side], e.min_fragment_frac)
            if n_rm and frac_rm >= 0.001:
                ctx.warnings.append(f"mask_{side}: dropped {n_rm} stray fragment(s) ({frac_rm:.1%} of the mask area, "
                                    f"each < {e.min_fragment_frac:.0%} of the main subject)")
        except MK.MaskError as err:
            ctx.fallback_reasons.append(f"mask_{side} unusable: {err}")
            masks[side] = None
    ma_src, mb_src = masks["a"], masks["b"]
    sa = AL.subject_stats(_src_mask_to_canvas(ma_src, A.base, ctx.canvas)) if ma_src is not None else None
    sb = AL.subject_stats(_src_mask_to_canvas(mb_src, B.base, ctx.canvas)) if mb_src is not None else None
    if sa is None or sb is None:
        miss = [s for s, st in (("A", sa), ("B", sb)) if st is None]
        ctx.fallback_reasons.append(f"missing or empty subject mask for {', '.join(miss)}: no morph, direct hard cut")
        ctx.pair_fallback = "hard_cut"
        ctx.align = AL.Alignment(R=G.identity(), Z_a=G.identity(), push_a=1.0, scale_b=1.0, rot_deg=0.0,
                                 desired_scale=1.0, residual_offset_px=float("nan"), residual_log_scale=0.0,
                                 notes=["no alignment (mask missing)"])
    else:
        # A's push-in must ramp smoothly during pure A: cap it by the pure-A footage available
        n_push_req = max(1, int(round(e.push_in_s * ctx.fps)))
        ramp_ok = min(1.0, len(tl.pure_a) / n_push_req)
        import copy

        e_eff = copy.copy(e)
        e_eff.max_push_in = 1.0 + (e.max_push_in - 1.0) * ramp_ok
        ctx.align = AL.align_subjects(sa, sb, ctx.canvas, AL.source_domain(B.base, B.wh), e_eff)
        if ramp_ok < 1 and e.max_push_in > 1:
            ctx.align.notes.append(f"A push-in limited to x{e_eff.max_push_in:.3f}: only {len(tl.pure_a)} pure-A frames "
                                   f"for a {n_push_req}-frame ramp")
        if not G.corners_covered(G.compose(ctx.align.R, B.base), B.wh, ctx.canvas, tol_px=0.5) and e.rotation_align:
            e_eff.rotation_align = False
            ctx.align = AL.align_subjects(sa, sb, ctx.canvas, AL.source_domain(B.base, B.wh), e_eff)
            ctx.align.notes.append("rotation disabled: rotated B could not cover the canvas")
    ctx.C_a = G.compose(ctx.align.Z_a, A.base)
    ctx.C_b = G.compose(ctx.align.R, B.base)
    if not G.corners_covered(ctx.C_b, B.wh, ctx.canvas, tol_px=0.5):
        ctx.warnings.append("aligned B does not cover the canvas: B alignment reset to identity (morph absorbs it)")
        sbc = sb.centroid if sb else ((ctx.canvas[0] - 1) / 2, (ctx.canvas[1] - 1) / 2)
        tgt = G.apply(ctx.align.Z_a, [sa.centroid])[0] if sa else np.asarray(sbc)
        ctx.align = AL.Alignment(R=G.identity(), Z_a=ctx.align.Z_a, push_a=ctx.align.push_a, scale_b=1.0, rot_deg=0.0,
                                 desired_scale=ctx.align.desired_scale,
                                 residual_offset_px=float(np.linalg.norm(np.asarray(sbc) - tgt)),
                                 residual_log_scale=float(math.log(ctx.align.desired_scale * ctx.align.push_a)),
                                 notes=ctx.align.notes + ["B alignment reset to identity (coverage)"])
        ctx.C_b = B.base
    ctx.report["alignment"] = ctx.align.to_dict()
    ctx.report["alignment"]["subject_a"] = sa.to_dict() if sa else None
    ctx.report["alignment"]["subject_b"] = sb.to_dict() if sb else None
    ctx.report["alignment"]["crop_fraction_b"] = float(1 - 1 / ctx.align.scale_b ** 2)
    ctx.report["alignment"]["crop_fraction_a"] = float(1 - 1 / ctx.align.push_a ** 2)
    return ma_src, mb_src


def _windows(ctx: Ctx):
    e, tl = ctx.cfg.edit, ctx.tl
    plate = int(round(e.plate_window_s * ctx.fps))
    sa, sb = ctx.report["shots"]["a_shot"], ctx.report["shots"]["b_shot"]
    a0 = max(sa[0], min(tl.a_idx) - plate, min(ctx.A.frames))
    a1 = min(sa[1] - 1, max(tl.a_idx) + plate, max(ctx.A.frames))
    b0 = max(sb[0], min(tl.b_idx) - plate, min(ctx.B.frames))
    b1 = min(sb[1] - 1, max(tl.b_idx) + plate, max(ctx.B.frames))
    ctx.win_a = [i for i in range(a0, a1 + 1) if i in ctx.A.frames]
    ctx.win_b = [i for i in range(b0, b1 + 1) if i in ctx.B.frames]
    ctx.fa = np.stack([warp_frame(ctx.A.frames[i], ctx.C_a, ctx.canvas) for i in ctx.win_a])
    ctx.fb = np.stack([warp_frame(ctx.B.frames[i], ctx.C_b, ctx.canvas) for i in ctx.win_b])


def _feather_px(ctx):
    return ctx.cfg.edit.feather_px_at_1080p * ctx.canvas[1] / 1080.0


def _external_masks(ctx: Ctx, side: str, anchor_mask_canvas: np.ndarray) -> dict[int, np.ndarray] | None:
    """Per-frame masks (window position -> canvas mask) from a supplied sequence or SAM 2."""
    cfg = ctx.cfg
    clip, C, win, frames = (ctx.A, ctx.C_a, ctx.win_a, ctx.fa) if side == "a" else (ctx.B, ctx.C_b, ctx.win_b, ctx.fb)
    seq_path = cfg.mask_sequence_a if side == "a" else cfg.mask_sequence_b
    if seq_path:
        seq = MK.load_sequence(seq_path, clip.wh)
        out = {p: _src_mask_to_canvas(seq[i], C, ctx.canvas) for p, i in enumerate(win) if i in seq}
        ctx.report.setdefault("masks", {})[f"sequence_{side}"] = {"path": seq_path, "frames_covered": len(out),
                                                                  "window": len(win)}
        return out
    if cfg.edit.mask_propagation == "sam2":
        anchor = ctx.tl.anchor_a if side == "a" else ctx.tl.anchor_b
        try:
            from .sam2_masks import propagate_masks

            out = propagate_masks(frames, win.index(anchor), anchor_mask_canvas, tag=side,
                                  cache_dir=str(ctx.out / ".cache"))
            ctx.report.setdefault("masks", {})[f"sam2_{side}"] = {"frames": len(out)}
            return out
        except Exception as err:  # server unreachable etc. -> classical tracking, reported
            ctx.warnings.append(f"SAM 2 propagation failed for {side.upper()} ({err}); using classical tracking")
            ctx.report.setdefault("masks", {})[f"sam2_{side}"] = {"error": str(err)}
    return None


def _overlays(ctx: Ctx):
    """Detect burned-in overlays over each clip's overlap frames and build overlay-free copies
    of the analysis windows (used for tracking, clean plates and the subject layers; the
    original pixels are put back screen-fixed at composite time)."""
    tl = ctx.tl
    out = []
    rep = ctx.report.setdefault("overlays", {})
    for side, frames, win, idx in (("a", ctx.fa, ctx.win_a, tl.a_idx), ("b", ctx.fb, ctx.win_b, tl.b_idx)):
        if not ctx.cfg.edit.detect_overlays:
            O, st = np.zeros(frames.shape[1:3], np.float32), {"reason": "disabled"}
        else:
            O, st = OV.detect_static_overlay(frames[[win.index(i) for i in idx]])
        rep[side] = st
        if O.any():
            clean = np.stack([OV.inpaint_overlay(f, O) for f in frames])
        else:
            clean = frames
        setattr(ctx, f"f{side}_fg", clean)
        out.append(O)
    if out[0].any() or out[1].any():
        ctx.warnings.append("burned-in overlays (subtitles / logos) detected: kept screen-fixed and faded with their "
                            "clip's background instead of morphing with the subject "
                            f"(A {rep['a'].get('area_fraction', 0):.1%}, B {rep['b'].get('area_fraction', 0):.1%} of the frame)")
    return out[0], out[1]


def _face_pairs(ctx: Ctx, ma0, mb0, manual):
    """Add facial-feature correspondences (eyes, nose, mouth, jaw) when both anchors show a face."""
    from . import face as FR

    tl = ctx.tl
    rep = ctx.report.setdefault("face_landmarks", {})
    try:
        pa, pb, info = FR.detect_pair(ctx.fa[ctx.win_a.index(tl.anchor_a)], ma0, ctx.fb[ctx.win_b.index(tl.anchor_b)],
                                      mb0, cache_dir=str(ctx.out / ".cache"))
    except Exception as err:  # server unreachable etc.: silhouette correspondences only, reported
        ctx.warnings.append(f"face landmarks unavailable ({err}); silhouette correspondences only")
        rep["error"] = str(err)
        return manual
    rep.update(info)
    if pa is None:
        ctx.warnings.append("face landmarks: no face found in " + " and ".join(
            s for s, ok in (("A", info["face_a"]), ("B", info["face_b"])) if not ok))
        return manual
    keep = FR.select_pairs(pa, pb, ma0, mb0)
    rep["pairs"] = int(len(keep))
    if len(keep) < 6:
        ctx.warnings.append(f"face landmarks: only {len(keep)} usable pairs inside both masks; not used")
        return manual
    rep["points_a"], rep["points_b"] = pa[keep].round(1).tolist(), pb[keep].round(1).tolist()
    if manual is None:
        return pa[keep], pb[keep]
    return np.vstack([manual[0], pa[keep]]), np.vstack([manual[1], pb[keep]])


def _analyse(ctx: Ctx, ma_src, mb_src):
    e, tl = ctx.cfg.edit, ctx.tl
    fpx = _feather_px(ctx)
    scale_px = ctx.canvas[1] / 1080.0
    pa_pos, pb_pos = ctx.win_a.index(tl.anchor_a), ctx.win_b.index(tl.anchor_b)
    # the given masks are used as-is (anti-aliased by the canvas resampling); the artistic feather
    # is applied once per frame to the final coverage (compositor.feather_layer)
    ma0 = _src_mask_to_canvas(ma_src, ctx.C_a, ctx.canvas)
    mb0 = _src_mask_to_canvas(mb_src, ctx.C_b, ctx.canvas)
    # burned-in overlays (subtitles / watermarks): screen-fixed, not part of the subject
    ctx.ov_a, ctx.ov_b = _overlays(ctx)
    ma0, add_a = OV.bridge_mask(ma0, ctx.ov_a)
    mb0, add_b = OV.bridge_mask(mb0, ctx.ov_b)
    for side, add, m in (("A", add_a, ma0), ("B", add_b, mb0)):
        if add:
            ctx.warnings.append(f"subject {side}: mask gap under a burned-in text band closed "
                                f"({add / max((m > 0.5).sum(), 1):.1%} of the subject)")
    qa = {"a": {**MK.main_component(ma0)[1], "truncation": MK.truncation(ma0)},
          "b": {**MK.main_component(mb0)[1], "truncation": MK.truncation(mb0)}}
    ctx.report.setdefault("masks", {})["anchor_qa"] = qa
    for s in ("a", "b"):
        if qa[s]["truncation"] > 0.35:
            ctx.warnings.append(f"subject {s.upper()} is heavily truncated by the frame edge ({qa[s]['truncation']:.0%})")
    manual = None
    if ctx.cfg.landmarks.a:
        W_a, H_a = ctx.A.wh
        W_b, H_b = ctx.B.wh
        la = G.apply(ctx.C_a, [[x * W_a - 0.5, y * H_a - 0.5] for x, y in ctx.cfg.landmarks.a])
        lb = G.apply(ctx.C_b, [[x * W_b - 0.5, y * H_b - 0.5] for x, y in ctx.cfg.landmarks.b])
        manual = (la, lb)
    if e.face_landmarks == "auto":
        manual = _face_pairs(ctx, ma0, mb0, manual)
    ctx.lm = CR.match_anchor_landmarks(ma0, mb0, n=e.contour_samples, rings=tuple(e.interior_rings),
                                       outer_px=e.outer_ring_px_at_1080p * scale_px, manual=manual)
    st = ctx.lm.stats
    for s in ("a", "b"):
        t = st[f"topology_{s}"]
        if t["main_component_fraction"] < e.min_main_component:
            ctx.fallback_reasons.append(f"topology: subject {s.upper()} main component holds only "
                                        f"{t['main_component_fraction']:.0%} of the mask")
        if t["hole_fraction"] > e.max_hole_fraction:
            ctx.fallback_reasons.append(f"topology: subject {s.upper()} has holes ({t['hole_fraction']:.0%} of its area)")
    if st["shape_residual"] > e.max_shape_residual:
        ctx.fallback_reasons.append(f"silhouettes too dissimilar for a mesh morph (residual {st['shape_residual']:.2f} > "
                                    f"{e.max_shape_residual})")
    dil = int(round(e.outer_ring_px_at_1080p * scale_px + 3))
    k = np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)
    ctx.mesh = MS.build_fixed_mesh(ctx.lm.pa, ctx.lm.pb, ctx.lm.tris,
                                   domain_a=cv2.dilate((ma0 > 0.5).astype(np.uint8), k),
                                   domain_b=cv2.dilate((mb0 > 0.5).astype(np.uint8), k))
    # within-clip propagation
    ext_a = _external_masks(ctx, "a", ma0)
    ext_b = _external_masks(ctx, "b", mb0)
    cids = ctx.lm.contour_ids()
    # fold repair moves outer-ring points first (they only carry the feathered fringe)
    rw = np.array([0.3 if k == "outer" else 1.0 for k in ctx.lm.kind])
    ctx.tr_a = TR.propagate_landmarks(ctx.fa_fg, ma0, pa_pos, ctx.lm.pa, ctx.win_a,
                                      masks_ext=None if ext_a is None else {ctx.win_a[p]: m for p, m in ext_a.items()},
                                      contour_ids=cids, cidx=ctx.lm.cidx, frac=ctx.lm.frac, tris=ctx.mesh.tris,
                                      exclude=ctx.ov_a > 0.1 if ctx.ov_a.any() else None, repair_weights=rw)
    ctx.tr_b = TR.propagate_landmarks(ctx.fb_fg, mb0, pb_pos, ctx.lm.pb, ctx.win_b,
                                      masks_ext=None if ext_b is None else {ctx.win_b[p]: m for p, m in ext_b.items()},
                                      contour_ids=cids, cidx=ctx.lm.cidx, frac=ctx.lm.frac, tris=ctx.mesh.tris,
                                      exclude=ctx.ov_b > 0.1 if ctx.ov_b.any() else None, repair_weights=rw)
    ctx.ma = _masks_through_mesh(ctx, ctx.tr_a, ma0, pa_pos, ext_a, "a")
    ctx.mb = _masks_through_mesh(ctx, ctx.tr_b, mb0, pb_pos, ext_b, "b")
    ctx.report["masks"]["temporal_qa_a"] = MK.temporal_qa([ctx.ma[ctx.win_a.index(i)] for i in tl.a_idx])
    ctx.report["masks"]["temporal_qa_b"] = MK.temporal_qa([ctx.mb[ctx.win_b.index(i)] for i in tl.b_idx])
    ctx.report["masks"]["source"] = {"a": "sequence/sam2" if ext_a else "anchor mask + landmark tracking",
                                     "b": "sequence/sam2" if ext_b else "anchor mask + landmark tracking"}
    # tracking QA over the overlap. A tracking error only shows where the warp is visible: the A
    # layer is displaced by s (shape progress) and seen with weight 1-c (texture), and B's warp
    # target depends on A's geometry by 1-s while B is seen with weight c -> sensitivity
    # w(u) = s(1-c) + (1-s)c, which is 0 at both endpoints. Gate on 1 - (1-conf) * w.
    sens = [e.shape_curve(u) * (1 - e.texture_curve(u)) + (1 - e.shape_curve(u)) * e.texture_curve(u) for u in tl.u]
    conf_a = [ctx.tr_a.confidence[ctx.win_a.index(i)] for i in tl.a_idx]
    conf_b = [ctx.tr_b.confidence[ctx.win_b.index(i)] for i in tl.b_idx]
    eff_a = [1 - (1 - c) * w for c, w in zip(conf_a, sens)]
    eff_b = [1 - (1 - c) * w for c, w in zip(conf_b, sens)]
    ctx.report["tracking"] = {"a": ctx.tr_a.stats, "b": ctx.tr_b.stats,
                              "overlap_min_confidence_a": float(min(conf_a)),
                              "overlap_min_confidence_b": float(min(conf_b)),
                              "overlap_min_effective_confidence_a": float(min(eff_a)),
                              "overlap_min_effective_confidence_b": float(min(eff_b))}
    if min(eff_a) < e.min_track_confidence or min(eff_b) < e.min_track_confidence:
        ctx.fallback_reasons.append(f"unstable tracks (min visibility-weighted confidence A {min(eff_a):.2f}, "
                                    f"B {min(eff_b):.2f} < {e.min_track_confidence})")
    # mesh validity at every transition frame (A, B and intermediate geometry)
    shape = e.shape_curve
    bad_frames, fold_total = [], 0
    for k_, (ia, ib, u) in enumerate(zip(tl.a_idx, tl.b_idx, tl.u)):
        PA, PB = ctx.tr_a.at(ia), ctx.tr_b.at(ib)
        s = shape(u)
        PM = (1 - s) * PA + s * PB
        v = MS.validate(ctx.mesh, PA, PB, PM)
        if not v["ok"]:
            bad_frames.append(k_)
            fold_total += v["inverted"] + v["degenerate"]
            ctx.invalid_tris[k_] = MS.bad_triangles(ctx.mesh, PM)
    ctx.report["mesh"] = {"kind": ctx.mesh.kind, "n_triangles": ctx.mesh.n_tris, "n_landmarks": ctx.lm.n,
                          "invalid_frames": bad_frames, "bad_triangle_count": fold_total}
    if len(bad_frames) > e.max_invalid_frames:
        ctx.fallback_reasons.append(f"mesh folds/degenerate triangles in {len(bad_frames)} transition frame(s)")
    # coverage: the fixed mesh must contain the subject masks (anchor masks + every overlap frame)
    def coverage(P, m):
        ids, bbox = MS.raster_ids(ctx.mesh, P, m.shape)
        dom = np.zeros(m.shape, bool)
        if ids.size:
            dom[bbox[1]:bbox[3], bbox[0]:bbox[2]] = ids >= 0
        mm = m > 0.5
        return float((mm & dom).sum() / max(mm.sum(), 1))

    cov_a = [coverage(ctx.lm.pa, ma0)] + [coverage(ctx.tr_a.at(i), ctx.ma[ctx.win_a.index(i)]) for i in tl.a_idx]
    cov_b = [coverage(ctx.lm.pb, mb0)] + [coverage(ctx.tr_b.at(i), ctx.mb[ctx.win_b.index(i)]) for i in tl.b_idx]
    ctx.report["mesh"]["mask_coverage"] = {"a_anchor": cov_a[0], "b_anchor": cov_b[0], "a_min": min(cov_a),
                                           "b_min": min(cov_b)}
    if min(cov_a) < e.min_mesh_coverage or min(cov_b) < e.min_mesh_coverage:
        ctx.fallback_reasons.append(f"mesh coverage of the subject too low (A {min(cov_a):.3f}, B {min(cov_b):.3f} < "
                                    f"{e.min_mesh_coverage})")
    # clean plates
    tgt_a = [ctx.win_a.index(i) for i in tl.a_idx]
    tgt_b = [ctx.win_b.index(i) for i in tl.b_idx]
    dil_px = int(round(max(3.0, 2 * fpx + 2)))
    margin = int(round(e.plate_margin_px_at_1080p * scale_px))
    ctx.plates_a = BG.build_clean_backgrounds(ctx.fa_fg, ctx.ma, tgt_a, pa_pos, dilate_px=dil_px, hole_margin_px=margin)
    ctx.plates_b = BG.build_clean_backgrounds(ctx.fb_fg, ctx.mb, tgt_b, pb_pos, dilate_px=dil_px, hole_margin_px=margin)
    ctx.report["plates"] = {"a": ctx.plates_a.stats, "b": ctx.plates_b.stats}


def _masks_through_mesh(ctx, tr, m0, anchor_pos, ext, side):
    """Per-frame masks: the anchor mask carried through the fixed mesh by the tracked landmarks.
    External masks (sequence / SAM 2) replace it only where they agree with the tracked
    estimate (QA gate); the given anchor mask is never replaced."""
    T = len(tr.frames)
    out = np.zeros((T, *m0.shape), np.float32)
    rejected = []
    # parts of the mask outside the main component (the mesh covers only the main one) are carried
    # rigidly with the landmarks' mean motion, so the per-frame mask stays consistent with the anchor
    main, _ = MK.main_component(m0)
    main = cv2.dilate(main, np.ones((5, 5), np.uint8)).astype(np.float32)
    secondary = np.clip(m0 * (1.0 - main), 0, 1)
    has_sec = bool((secondary > 0.5).sum() >= 16)
    H, W = m0.shape
    for t in range(T):
        if t == anchor_pos:
            out[t] = m0
            continue
        w, _ = MS.warp_image(ctx.mesh, (m0 * main)[..., None], tr.points[anchor_pos], tr.points[t])
        tracked = np.clip(w[..., 0] if w.ndim == 3 else w, 0, 1)
        if has_sec:
            d = (tr.points[t] - tr.points[anchor_pos]).mean(0)
            moved = cv2.warpAffine(secondary, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), flags=cv2.INTER_LINEAR)
            tracked = np.maximum(tracked, moved)
        if ext is not None and t in ext:
            if 1.0 - MK.iou(ext[t], tracked) <= ctx.cfg.edit.max_mask_disagreement and (ext[t] > 0.5).any():
                out[t] = ext[t]
                continue
            rejected.append(int(tr.frames[t]))
        out[t] = tracked
    if rejected:
        ctx.warnings.append(f"external masks for {side.upper()} frames {rejected} disagree with tracking "
                            f"(1-IoU > {ctx.cfg.edit.max_mask_disagreement}); tracked masks used there")
    return out


# ------------------------------------------------------------------ per-frame layers
def _rigid_maps(ctx):
    """Per transition frame: similarity mapping A's CURRENT subject onto B's current subject
    (centroid + sqrt-area size of the tracked masks, lightly smoothed in time), so the rigid
    dissolve interpolates between coincident placements at every frame (no double silhouette)."""
    tl = ctx.tl
    stats = []
    for ia, ib in zip(tl.a_idx, tl.b_idx):
        sa = AL.subject_stats(ctx.ma[ctx.win_a.index(ia)], main_only=False)
        sb = AL.subject_stats(ctx.mb[ctx.win_b.index(ib)], main_only=False)
        if sa is None or sb is None:
            stats.append(None)
        else:
            stats.append([*sa.centroid, math.log(sa.size), *sb.centroid, math.log(sb.size)])
    good = [x for x in stats if x is not None]
    if not good:
        return [(G.identity(), G.identity(), (0, 0), (0, 0))] * tl.n
    arr = np.array([x if x is not None else good[0] for x in stats], float)
    if len(arr) >= 3:
        pad = np.vstack([arr[:1], arr, arr[-1:]])
        arr = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
    out = []
    for ax, ay, ls_a, bx, by, ls_b in arr:
        T_ab = G.compose(G.similarity(0, 0, bx, by), G.similarity(ls_b - ls_a), G.similarity(0, 0, -ax, -ay))
        out.append((T_ab, G.invert(T_ab), (ax, ay), (bx, by)))
    return out


def _layers(ctx: Ctx, k: int, need_color: bool = True):
    """Foreground layers of transition frame k. Returns (Q, m, info)."""
    e, tl = ctx.cfg.edit, ctx.tl
    ia, ib, u = tl.a_idx[k], tl.b_idx[k], tl.u[k]
    pa, pb = ctx.win_a.index(ia), ctx.win_b.index(ib)
    s, c = e.shape_curve(u), e.texture_curve(u)
    H, W = ctx.canvas[1], ctx.canvas[0]
    if need_color:
        Ia, Ib = CP.srgb_to_linear(ctx.fa_fg[pa]), CP.srgb_to_linear(ctx.fb_fg[pb])
        Ga, Gb = CP.srgb_to_linear(ctx.plates_a.plates[pa]), CP.srgb_to_linear(ctx.plates_b.plates[pb])
        Qa, Qb = CP.premultiply(Ia, ctx.ma[pa], Ga), CP.premultiply(Ib, ctx.mb[pb], Gb)
    else:
        Qa = Qb = np.zeros((H, W, 3), np.float32)
    info = {}
    if ctx.fg_mode == "object_morph":
        PA, PB = ctx.tr_a.points[pa], ctx.tr_b.points[pb]
        PM = (1 - s) * PA + s * PB
        ids_bbox = MS.raster_ids(ctx.mesh, PM, (H, W))
        va_src = None if ctx.ov_a is None or not ctx.ov_a.any() else 1.0 - ctx.ov_a
        vb_src = None if ctx.ov_b is None or not ctx.ov_b.any() else 1.0 - ctx.ov_b
        la, ia_ = warp_foreground(ctx.mesh, Qa, ctx.ma[pa], PA, PM, ids_bbox, e.foreground_warp, va_src)
        lb, ib_ = warp_foreground(ctx.mesh, Qb, ctx.mb[pb], PB, PM, ids_bbox, e.foreground_warp, vb_src)
        info = {"PM": PM, "jacobian_ok": ia_["jacobian_ok"] and ib_["jacobian_ok"]}
    else:  # aligned_subject_dissolve: rigid similarity interpolation, no non-rigid warp
        T_ab, T_ba, ca, cb = ctx._rigid[k]
        la = rigid_layer(Qa, ctx.ma[pa], G.interpolate_about(G.identity(), T_ab, s, ca))
        lb = rigid_layer(Qb, ctx.mb[pb], G.interpolate_about(T_ba, G.identity(), s, cb))
    Q, m = CP.blend_layers(la.Q, la.m, CP.soften_validity(la.valid), lb.Q, lb.m, CP.soften_validity(lb.valid), c)
    ramp = e.feather_ramp
    wf = 1.0 if ramp <= 0 else float(smoothstep(min(u, 1.0 - u) / ramp))
    Q, m = CP.feather_layer(Q, m, 0.5 * _feather_px(ctx) * wf)
    return Q, m, info


def _background_weight(ctx: Ctx, mode: str, k: int, shape_hw):
    e, tl = ctx.cfg.edit, ctx.tl
    u = tl.u[k]
    if mode == "short_dissolve":
        return float(e.background_curve(u))
    if mode == "snap":
        return float(ctx._snap_w[k])
    if mode == "object_reveal":
        d, r0, r1, edge = ctx._reveal
        rad = r0 + (r1 - r0) * e.reveal_curve(u)
        return BG.reveal_alpha(d, rad, edge)
    raise ValueError(mode)


def _guard(ctx: Ctx, u: float):
    g = ctx.cfg.edit.endpoint_guard
    if g <= 0:
        return (1.0 if u <= 0 else 0.0), (1.0 if u >= 1 else 0.0)
    return float(1 - smoothstep(u / g)), float(smoothstep((u - (1 - g)) / g))


# ------------------------------------------------------------------ decisions
def _decide(ctx: Ctx):
    e = ctx.cfg.edit
    if ctx.tl.fallback:
        ctx.pair_fallback = ctx.pair_fallback or ctx.tl.fallback
        ctx.fallback_reasons.append("overlap too short: " + "; ".join(ctx.tl.warnings))
    if ctx.pair_fallback:
        ctx.fg_mode = "none"
        return
    nonrigid_bad = [r for r in ctx.fallback_reasons if r.startswith(("topology", "silhouettes", "mesh", "unstable", "TPS"))]
    if nonrigid_bad:
        ctx.fg_mode = "aligned_subject_dissolve"
    ctx._rigid = _rigid_maps(ctx)


def _prepass(ctx: Ctx):
    """Coverage-only pass: intermediate silhouettes (reveal seed) + visible inpainted area per mode."""
    e, tl = ctx.cfg.edit, ctx.tl
    H, W = ctx.canvas[1], ctx.canvas[0]
    ctx._snap_w = BG.snap_weights(np.asarray(tl.u), e.snap_fraction, e.snap_soften_frames)
    ms = []
    jac_ok = True
    for k in range(tl.n):
        _, m, info = _layers(ctx, k, need_color=False)
        jac_ok &= info.get("jacobian_ok", True)
        ms.append(m.astype(np.float16))
    if not jac_ok and ctx.fg_mode == "object_morph":
        ctx.fallback_reasons.append("TPS Jacobian not positive inside the silhouette")
        ctx.fg_mode = "aligned_subject_dissolve"
        return _prepass(ctx)
    seed = ms[(tl.n - 1) // 2].astype(np.float32)
    if (seed > 0.5).sum() < 16:
        seed = np.maximum(ctx.ma[ctx.win_a.index(tl.anchor_a)], ctx.mb[ctx.win_b.index(tl.anchor_b)])
    if (seed > 0.5).sum() < 16:
        cx, cy = ctx.canvas[0] // 2, ctx.canvas[1] // 2
        seed = np.zeros((H, W), np.float32)
        seed[cy - 2:cy + 3, cx - 2:cx + 3] = 1
        ctx.warnings.append("empty intermediate silhouette: reveal seeded at the frame centre")
    d = BG.reveal_field(seed)
    edge = float(e.reveal_edge_frac * math.hypot(W, H))
    r0, r1 = BG.reveal_radius_range(d, edge)
    ctx._reveal = (d, r0, r1, edge)
    area = 0.5 * (float((ctx.ma[ctx.win_a.index(tl.anchor_a)] > 0.5).sum()) +
                  float((ctx.mb[ctx.win_b.index(tl.anchor_b)] > 0.5).sum()))
    vis = {}
    for mode in MORPH_MODES:
        worst = 0.0
        for k in range(tl.n):
            pa, pb = ctx.win_a.index(tl.a_idx[k]), ctx.win_b.index(tl.b_idx[k])
            b = _background_weight(ctx, mode, k, (H, W))
            ga, gb = _guard(ctx, tl.u[k])
            keep = (1 - ms[k].astype(np.float32)) * (1 - ga - gb)
            v = keep * ((1 - b) * ctx.plates_a.residual[pa] + b * ctx.plates_b.residual[pb])
            worst = max(worst, float(v.sum()) / max(area, 1.0))
        vis[mode] = worst
    ctx._visible_holes = vis
    ctx._ms = ms


# ------------------------------------------------------------------ camera path for pure segments
def _camera(ctx: Ctx):
    e, tl = ctx.cfg.edit, ctx.tl
    fps = ctx.fps
    n_pa, n_pb = len(tl.pure_a), len(tl.pure_b)
    push = ctx.align.push_a
    n_push = max(1, min(n_pa, int(round(e.push_in_s * fps)))) if n_pa else 0
    # A's push is a zoom about a fixed point (pivot) of Z_a; ramp its log-scale about that same pivot
    Za = ctx.align.Z_a
    sz = math.exp(G.SimParams.of(Za).log_s)
    pa_c = (Za[:2, 2] / (1.0 - sz)).tolist() if abs(sz - 1.0) > 1e-9 else None
    A_tf = []
    for j in range(n_pa):
        if push > 1 + 1e-9 and pa_c is not None:
            w = smootherstep((j - (n_pa - n_push) + 1) / n_push) if j >= n_pa - n_push else 0.0
            Z = G.similarity_about(tuple(pa_c), math.log(push) * float(w))
        else:
            Z = G.identity()
        A_tf.append(G.compose(Z, ctx.A.base))
    rel = max(1, min(n_pb, int(round(e.release_duration_s * fps)))) if n_pb else 1
    sb = ctx.report["alignment"]["subject_b"]
    pivot = tuple(G.apply(ctx.align.R, [sb["centroid"]])[0]) if sb else None
    B_tf, B_tf_hc, log = [], [], {}
    if n_pb:
        # hold=1: the first pure-B frame keeps exactly the overlap's alignment (no clamp-smoothing zoom pop)
        rel = max(1, min(rel, n_pb - 1)) if n_pb > 1 else 1
        Rs, log = release_path(ctx.align.R, n_pb, 1, rel, ctx.B.base, ctx.B.wh, ctx.canvas, pivot)
        B_tf = [G.compose(Rk, ctx.B.base) for Rk in Rs]
        B_tf_hc = B_tf
        log = {"release_frames": rel, "release_shortened": rel < int(round(e.release_duration_s * fps)),
               "max_extra_zoom": float(max(log["extra_zoom"]))}
    # optional shared camera push through the morph (applied to the composited canvas)
    n_tot = tl.total_frames
    Zs = [G.identity()] * n_tot
    push_through = e.push_through
    rel_req = max(1, int(round(e.release_duration_s * fps)))
    if push_through > 1 + 1e-9 and rel < rel_req:  # the de-zoom must not be squeezed into a few frames
        push_through = 1.0 + (push_through - 1.0) * rel / rel_req
    if push_through > 1 + 1e-9:
        n_in = min(n_pa, int(round(e.push_in_s * fps))) + tl.n
        start = n_pa + tl.n - n_in
        cen = tuple(ctx.lm.stats["center_a"]) if ctx.lm is not None else ((ctx.canvas[0] - 1) / 2, (ctx.canvas[1] - 1) / 2)
        for g in range(n_tot):
            if g < start:
                w = 0.0
            elif g < n_pa + tl.n:
                w = smootherstep((g - start + 1) / n_in)
            else:
                w = 1.0 - smootherstep((g - (n_pa + tl.n) + 1) / rel)
            Zs[g] = G.similarity_about(cen, math.log(push_through) * float(w))
    ctx._cam = {"A": A_tf, "B": B_tf, "B_hc": B_tf_hc, "Z": Zs}
    ctx.report["camera"] = {"push_a": push, "push_in_frames": n_push, "release": log, "push_through": push_through}


def _apply_Z(ctx, img, g):
    Z = ctx._cam["Z"][g]
    if np.allclose(Z, G.identity()):
        return img
    W, H = ctx.canvas
    return cv2.warpAffine(img, Z[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _stream(ctx: Ctx, clip: Clip, path: str, indices: list[int]):
    """Yield (index, frame) for consecutive ``indices``: from memory when decoded already, otherwise
    decoded on the fly (whole-clip pure segments are never held in memory)."""
    if not indices:
        return
    if all(i in clip.frames for i in indices):
        for i in indices:
            yield i, clip.frames[i]
        return
    lo, hi = indices[0], indices[-1] + 1
    for i, f in media.iter_frames(path, ctx.fps, clip.wh, start_frame=lo, end_frame=hi):
        yield i, clip.frames.get(i, f)


# ------------------------------------------------------------------ rendering
def _render_all(ctx: Ctx, variants: list[str]):
    e, tl = ctx.cfg.edit, ctx.tl
    W, H = ctx.canvas
    writers = {v: media.VideoWriter(str(ctx.out / VARIANT_FILES[v]), (W, H), ctx.fps, crf=e.crf) for v in variants}
    n_pa = len(tl.pure_a)
    status = {}
    try:
        # pure A (shared by every variant)
        n_pa_w = n_pb_w = 0
        for j, (i, fr) in enumerate(_stream(ctx, ctx.A, ctx.cfg.video_a, tl.pure_a)):
            n_pa_w += 1
            f = _apply_Z(ctx, warp_frame(fr, ctx._cam["A"][j], ctx.canvas), j)
            for w in writers.values():
                w.write(f)
        # overlap
        key_q = [(q, int(round(q * (tl.n - 1)))) for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
        # hard cut: A plays to its anchor, B starts at its anchor. If B has no footage after its
        # anchor, the cut moves to the middle of the overlap (B's frames before its anchor).
        hc_mid = len(tl.pure_b) == 0
        k_cut = tl.n // 2 if hc_mid else tl.n
        if hc_mid:
            ctx.warnings.append("no B footage after its anchor: hard cuts placed mid-overlap")
        bg_mode_of = {}
        for v in variants:
            if v in MORPH_MODES:
                if ctx.pair_fallback:
                    bg_mode_of[v] = ctx.pair_fallback
                elif ctx._visible_holes[v] > e.max_visible_hole_frac:
                    bg_mode_of[v] = "full_dissolve"
                else:
                    bg_mode_of[v] = v
        for k in range(tl.n):
            g = n_pa + k
            pa, pb = ctx.win_a.index(tl.a_idx[k]), ctx.win_b.index(tl.b_idx[k])
            u = tl.u[k]
            Ia, Ib = CP.srgb_to_linear(ctx.fa[pa]), CP.srgb_to_linear(ctx.fb[pb])
            need_fg = any(m in MORPH_MODES for m in bg_mode_of.values())
            if need_fg:
                Q, m, info = _layers(ctx, k)
                ga, gb = _guard(ctx, u)
                Ga = CP.srgb_to_linear(ctx.plates_a.plates[pa])
                Gb = CP.srgb_to_linear(ctx.plates_b.plates[pb])
            for v in variants:
                mode = bg_mode_of.get(v, v)
                if mode in MORPH_MODES:
                    b = _background_weight(ctx, mode, k, (H, W))
                    bb = b[..., None] if isinstance(b, np.ndarray) else b
                    Gm = (1 - bb) * Ga + bb * Gb
                    out = CP.composite(Q, m, Gm)
                    if ctx.ov_a is not None and ctx.ov_a.any():
                        wa = ctx.ov_a[..., None] * (1 - bb)
                        out = (1 - wa) * out + wa * Ia
                    if ctx.ov_b is not None and ctx.ov_b.any():
                        wb = ctx.ov_b[..., None] * bb
                        out = (1 - wb) * out + wb * Ib
                    out = (1 - ga - gb) * out + ga * Ia + gb * Ib
                elif mode in ("full_dissolve",):
                    w_ = float(Curve(0.0, 1.0, "smoothstep")(u))
                    out = (1 - w_) * Ia + w_ * Ib
                elif mode in ("aligned_hard_cut", "hard_cut"):
                    out = Ia if k < k_cut else Ib
                else:
                    raise ValueError(mode)
                f = _apply_Z(ctx, CP.linear_to_srgb(out), g)
                writers[v].write(f)
                if v == _selected(ctx):
                    for q, kq in key_q:
                        if kq == k:
                            ctx.keyframes[q] = f
                            ctx.keyframe_label = "morph" if mode in MORPH_MODES else mode
            if need_fg:
                ctx.preview.append((k, info.get("PM")))
        # pure B
        recent = deque(maxlen=max(2, tl.b_idx[-1] + 2 - tl.anchor_b))
        for j, (i, fr_b) in enumerate(_stream(ctx, ctx.B, ctx.cfg.video_b, tl.pure_b)):
            recent.append((i, fr_b))
            n_pb_w += 1
            g = n_pa + tl.n + j
            f_rel = _apply_Z(ctx, warp_frame(fr_b, ctx._cam["B"][j], ctx.canvas), g)
            for v, w in writers.items():
                if v in ("aligned_hard_cut",) or bg_mode_of.get(v) in ("hard_cut", "aligned_hard_cut"):
                    # hard cut lands on B's anchor frame: B[anchor + j] with a 1-frame hold before releasing
                    src = tl.anchor_b + j
                    fr = ctx.B.frames.get(src)
                    if fr is None:
                        fr = next((f_ for i_, f_ in recent if i_ == src), fr_b)
                    w.write(_apply_Z(ctx, warp_frame(fr, ctx._cam["B_hc"][j], ctx.canvas), g))
                else:
                    w.write(f_rel)
            if j and j % 600 == 0:
                print(f"  pure B: {j}/{len(tl.pure_b)} frames", flush=True)
    finally:
        for w in writers.values():
            w.close()
    if n_pa_w != n_pa or n_pb_w != len(tl.pure_b):
        ctx.warnings.append(f"decoded fewer frames than expected (pure A {n_pa_w}/{n_pa}, pure B {n_pb_w}/{len(tl.pure_b)})")
    _add_audio(ctx, [ctx.out / VARIANT_FILES[v] for v in variants], n_pa_w, n_pb_w)
    for v in variants:
        if v in MORPH_MODES:
            rendered = bg_mode_of[v]
            if rendered == v and ctx.fg_mode == "object_morph":
                st, why = "ok", ""
            elif rendered == v:
                st, why = "degraded", "rigid aligned subject dissolve instead of a non-rigid morph: " + "; ".join(
                    ctx.fallback_reasons)
            elif rendered == "full_dissolve":
                st, why = "degraded", (f"visible reconstructed background {ctx._visible_holes[v]:.0%} of the subject area "
                                       f"> {e.max_visible_hole_frac:.0%}: full-frame dissolve, no foreground morph")
            else:
                st, why = "failed", "; ".join(ctx.fallback_reasons) or "no morph possible"
                if rendered == "aligned_hard_cut" and ctx.align.scale_b == 1.0 and np.allclose(ctx.align.R, G.identity()):
                    rendered = "hard_cut"
            status[v] = {"status": st, "reason": why, "rendered_as": rendered if rendered != v else (
                "object_morph+" + v if ctx.fg_mode == "object_morph" else "aligned_subject_dissolve+" + v),
                "path": VARIANT_FILES[v], "visible_reconstructed_fraction": ctx._visible_holes.get(v)}
        else:
            r_as = v
            why = ""
            if v == "aligned_hard_cut" and ctx.pair_fallback == "hard_cut":
                r_as, why = "hard_cut", "no alignment available (subject mask missing)"
            status[v] = {"status": "ok", "reason": why, "rendered_as": r_as, "path": VARIANT_FILES[v]}
    return status


def _add_audio(ctx: Ctx, paths, n_pa: int, n_pb: int):
    """Soundtrack of the cut: A's sound up to the end of the overlap, crossfaded over the morph into
    B's sound, which then plays on (both in sync with the pictures)."""
    e, tl, fps = ctx.cfg.edit, ctx.tl, ctx.fps
    has_a, has_b = ctx.A.info.has_audio, ctx.B.info.has_audio
    ctx.report["audio"] = {"mode": e.audio_mode, "a_has_audio": has_a, "b_has_audio": has_b}
    if e.audio_mode == "mute" or not (has_a or has_b):
        return
    a0 = (tl.pure_a[0] if n_pa else tl.a_idx[0]) / fps
    a = (ctx.cfg.video_a, has_a, a0, (n_pa + tl.n) / fps)
    b = (ctx.cfg.video_b, has_b, tl.b_idx[0] / fps, (tl.n + n_pb) / fps)
    for p in paths:
        media.mux_crossfade_audio(str(p), a, b, tl.n / fps)
    ctx.report["audio"].update({"a_source_start_s": a0, "b_source_start_s": b[2], "crossfade_s": tl.n / fps})


def _selected(ctx):
    return ctx.cfg.edit.background_mode


# ------------------------------------------------------------------ public API
def render_morph_pair(cfg: MorphConfig, output_dir: str, variants: list[str] | None = None) -> dict:
    t0 = time.time()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(cfg=cfg, out=out, fps=0.0, canvas=(0, 0))
    _load_inputs(ctx)
    if cfg.anchor_a or cfg.anchor_b:
        ctx.warnings.append("anchor_a/anchor_b bbox hints ignored: the subject masks are given")
    ma_src, mb_src = _align(ctx)
    variants = list(variants or VARIANT_FILES)
    if cfg.edit.background_mode not in variants:
        variants.append(cfg.edit.background_mode)
    if ctx.pair_fallback is None and not ctx.tl.fallback:
        _windows(ctx)
        try:
            _analyse(ctx, ma_src, mb_src)
        except (CR.CorrespondenceError, MK.MaskError) as err:
            ctx.fallback_reasons.append(f"analysis failed: {err}")
            ctx.pair_fallback = "aligned_hard_cut"
    _decide(ctx)
    if ctx.pair_fallback is None:
        _prepass(ctx)
    else:
        ctx._visible_holes = {}
        if ctx.win_a == []:
            _windows(ctx)
    _camera(ctx)
    status = _render_all(ctx, variants)
    sel = cfg.edit.background_mode
    if variants == [sel]:  # only the final video was asked for: no duplicate copy
        shutil.move(out / VARIANT_FILES[sel], out / "morph.mp4")
        status[sel]["path"] = "morph.mp4"
    else:
        shutil.copyfile(out / VARIANT_FILES[sel], out / "morph.mp4")
    status["morph"] = {**status[sel], "path": "morph.mp4", "selected_variant": sel}
    rep = ctx.report
    rep.update({
        "pair_id": cfg.pair_id, "config": cfg.to_dict(),
        "timeline": ctx.tl.to_dict(), "foreground_mode": ctx.fg_mode, "pair_fallback": ctx.pair_fallback,
        "fallback_reasons": ctx.fallback_reasons, "warnings": ctx.warnings, "variants": status,
        "visible_reconstructed_fraction": getattr(ctx, "_visible_holes", {}),
        "correspondence": {k: v for k, v in (ctx.lm.stats.items() if ctx.lm else []) if k != "contour_b_dense_index"},
        "render_seconds": round(time.time() - t0, 2),
    })
    from . import diagnostics as DG

    DG.write_all(ctx)
    rep["outputs"] = {}
    for v in list(status):
        if status[v]["path"] not in rep["outputs"]:
            rep["outputs"][status[v]["path"]] = media.probe_output(str(out / status[v]["path"]))
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(rep), f, indent=2, ensure_ascii=False)
    with open(out / "config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(cfg.to_dict()), f, indent=2, ensure_ascii=False)
    DG.write_markdown(ctx)
    return rep


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o
