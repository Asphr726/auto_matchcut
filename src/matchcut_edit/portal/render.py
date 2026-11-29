"""Phone-portal transition renderer: A (hand + green-screen phone) -> B (film).

Phases (output frames, 30 fps):
  phone : B plays inside the tracked screen, aligned to A's background (window effect)
  push  : virtual camera pushes in, the portal spreads out of the phone, stabilisation
          and colour grading release, A outside B's picture fades to letterbox black
  tail  : B full frame (letterboxed), untouched
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .. import framing, media
from . import anchor as anc
from . import color, motion, screen
from .camera import dolly_transforms, layer_transforms, letterbox_F, screen_push_transforms
from .config import PortalConfig
from .portal_mask import fields, noise_field, portal_alpha
from .timeline import Frame, build_timeline, dedup_frames

_LUT_LIN = ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4
_LUT_LIN[: 11] = np.arange(11) / 255.0 / 12.92
_LUT_LIN = _LUT_LIN.astype(np.float32)


def to_lin(rgb: np.ndarray) -> np.ndarray:
    return _LUT_LIN[rgb]


def to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0, 1)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8)


@dataclass
class Analysis:
    cfg: PortalConfig
    A: np.ndarray                 # (Na,H,W,3) de-duplicated phone frames
    B: np.ndarray                 # (Nb,h,w,3) film frames
    a_dropped: list
    b_active: tuple               # (x0,y0,x1,y1) px, B's picture inside burned-in bars
    quads: np.ndarray             # (Na,4,2)
    quad_info: list
    S: np.ndarray                 # (Na,3,3) A frame0 -> frame tau
    S_info: dict
    G: np.ndarray                 # (Nb,3,3) B frame j -> B ref
    G_info: dict
    H0: np.ndarray                # B ref -> A frame 0
    F: np.ndarray                 # B -> output (final letterbox)
    timeline: list
    col_src: tuple = None         # B Lab stats
    col_dst: tuple = None         # A background Lab stats
    noise: np.ndarray = None
    pivot_a: tuple = (0.0, 0.0)
    report: dict = field(default_factory=dict)
    fg: np.ndarray = None         # (Na,H,W) foreground (hand+arm+phone) matte, dolly mode
    _plates: dict = field(default_factory=dict)  # tau -> background plate with the foreground inpainted


def _poly_mask(hw, polys):
    m = np.zeros(hw, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float64)).astype(np.int32)], 255)
    return m


def analyze(cfg: PortalConfig, log=print) -> Analysis:
    W, H = cfg.size
    A_raw = media.read_frames(cfg.a, cfg.fps, (W, H))
    A, dropped = dedup_frames(A_raw, cfg.a_drop_dup_mad)
    B = media.read_frames(cfg.b, cfg.fps)
    log(f"A: {len(A_raw)} CFR frames, dropped duplicates {dropped} -> {len(A)}; B: {len(B)} frames {B.shape[2]}x{B.shape[1]}")
    bw, bh = B.shape[2], B.shape[1]
    box = framing.detect_active_area(B)
    b_active = framing.crop_px(box, (bw, bh))
    log(f"B active picture {b_active}")
    quads, qinfo = screen.track_quad(A, hsv_lo=tuple(cfg.hsv_lo), hsv_hi=tuple(cfg.hsv_hi))
    S, s_info = motion.r1_background_motion(A, quads, cfg.a_arm_poly, tuple(cfg.a_spire_roi))
    ref = cfg.anchor.b_ref_frame
    G, g_info = motion.m2_stabilization(B, ref, tuple(cfg.b_tower_roi), cfg.b_include_polys, cfg.b_exclude_polys,
                                        smooth_sigma=cfg.b_smooth_sigma)
    H0 = anc.similarity_from_anchor(cfg.anchor.scale, cfg.anchor.rot_deg, cfg.anchor.b_pt, cfg.anchor.a_pt)
    F = letterbox_F(b_active, (W, H))
    tl = build_timeline(len(A), len(B), cfg.fps, cfg.phone_s, cfg.push_s, cfg.b_start, cfg.turn_hold)
    # colour statistics: A background (no phone / hand), B picture during the phone stage
    n_phone = sum(1 for f in tl if f.phase == "phone")
    a_masks = []
    for k in range(0, len(A), 4):
        m = _poly_mask((H, W), [quads[k]])
        m = cv2.dilate(m, np.ones((61, 61), np.uint8)) | _poly_mask((H, W), [cfg.a_arm_poly])
        a_masks.append(255 - m)
    col_dst = color.stats_over(A[::4], a_masks)
    x0, y0, x1, y1 = b_active
    js = sorted({f.j for f in tl[:max(n_phone, 1)]})[::3]
    col_src = color.stats_over([B[j][y0:y1, x0:x1] for j in js])
    an = Analysis(cfg, A, B, dropped, b_active, quads, qinfo, S, s_info, G, g_info, H0, F, tl, col_src, col_dst,
                  noise_field((H, W), cfg.portal_noise_scale_px, cfg.seed), tuple(quads[0].mean(0)))
    if cfg.transition == "dolly":
        from . import fgmatte

        raw = fgmatte.ensure_raw_mattes(cfg.a, A, cfg.fps, cfg.a_drop_dup_mad, cfg.fg_cache_dir)
        an.fg = fgmatte.clean_mattes(raw, quads, A, cfg.fg_bg_boxes, S[:, :2, 2])
        log(f"foreground mattes {an.fg.shape} (cache {cfg.fg_cache_dir})")
    return an


def bg_plate(an: Analysis, tau: int) -> np.ndarray:
    """A frame tau with the foreground (hand, arm, phone) inpainted -- only ever seen
    where the dolly parallax uncovers background that the hand used to hide."""
    if tau not in an._plates:
        from .fgmatte import inpaint_plate

        an._plates[tau] = inpaint_plate(an.A[tau], an.fg[tau])
    return an._plates[tau]


def b_center(an: Analysis) -> tuple:
    x0, y0, x1, y1 = an.b_active
    return ((x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0)


def frame_params(an: Analysis, fr: Frame) -> dict:
    c = an.cfg
    z = c.zoom_curve(fr.u)
    w = 1.0 - c.stab_release_curve(fr.u)
    col = c.color_strength * (1 - c.color_curve(fr.u))
    if c.transition == "dolly":
        # B stays stabilised (locked to A's background) the whole way: the background
        # camera ends at F . A^-1 for whatever A is, so M == F at u=1 regardless of w,
        # and B's own camera motion fades in naturally as z -> 1.
        w = 1.0
        A_, M, Zbg, Zfg = dolly_transforms(an.S[fr.tau], an.H0, an.G[fr.j], w, an.F, z, an.quads[fr.tau],
                                           tuple(c.size), b_center(an), c.screen_fill_margin)
        return {"z": z, "f": z, "w": w, "p": 0.0, "col": col, "bars": c.bars_curve(fr.u), "A": A_, "M": M,
                "Za": Zbg, "Zfg": Zfg}
    if c.transition == "screen_push":
        f = (c.fit_curve or c.zoom_curve)(fr.u)
        A_, M, Za = screen_push_transforms(an.S[fr.tau], an.H0, an.G[fr.j], w, an.F, z, f, an.quads[fr.tau],
                                           tuple(c.size), b_center(an), c.screen_fill_margin)
        return {"z": z, "f": f, "w": w, "p": 0.0, "col": col, "bars": 0.0, "A": A_, "M": M, "Za": Za}
    A_, M, Za = layer_transforms(an.S[fr.tau], an.H0, an.G[fr.j], w, an.F, z, an.pivot_a, c.anchor.b_pt,
                                 c.r1_overzoom)
    return {"z": z, "f": z, "w": w, "p": c.portal_curve(fr.u), "col": col,
            "bars": c.bars_curve(fr.u), "A": A_, "M": M, "Za": Za}


def _zoom_of(M) -> float:
    return float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


def _warp(img, M, size, border=cv2.BORDER_CONSTANT, interp=cv2.INTER_LINEAR):
    if np.allclose(M, np.eye(3), atol=1e-9):
        return img.copy()
    return cv2.warpAffine(img, M[:2], size, flags=interp, borderMode=border)


def compose_frame(an: Analysis, fr: Frame, debug: bool = False):
    c = an.cfg
    W, H = c.size
    P = frame_params(an, fr)
    a = an.A[fr.tau]
    q = an.quads[fr.tau]
    # --- A layer (with green spill removed on the bezel ring) ---
    xs, ys = np.arange(W), np.arange(H)
    x0, y0 = np.floor(q.min(0) - c.despill_ring_px - 2).astype(int)
    x1, y1 = np.ceil(q.max(0) + c.despill_ring_px + 2).astype(int)
    ring = np.zeros((H, W), np.float32)
    sd = screen.polygon_sdf(q, xs[max(x0, 0):x1], ys[max(y0, 0):y1])
    ring[max(y0, 0):y1, max(x0, 0):x1] = np.clip(1 - sd / c.despill_ring_px, 0, 1)
    a = screen.despill(a, ring)
    occ = screen.occluder_alpha(an.A[fr.tau], q, c.occluder_band_px)
    if c.transition == "screen_push":
        return _compose_screen_push(an, fr, P, a, q, occ, debug)
    if c.transition == "dolly":
        return _compose_dolly(an, fr, P, a, q, occ, debug)
    matte = screen.quad_matte(q, (H, W), c.corner_radius_px, c.inset_px, c.matte_feather_px)
    scr = matte * (1 - occ)
    a_out = _warp(a, P["Za"], (W, H), border=cv2.BORDER_REPLICATE)
    scr_out = _warp(scr, P["Za"], (W, H))
    # --- B layer ---
    b = an.B[fr.j]
    if P["col"] > 1e-4:
        b = color.reinhard(b, an.col_src, an.col_dst, P["col"], tuple(c.std_ratio_clamp))
    b_out = _warp(b, P["M"], (W, H))
    bx0, by0, bx1, by1 = an.b_active
    rect = np.array([[bx0 - 0.5, by0 - 0.5], [bx1 - 0.5, by0 - 0.5], [bx1 - 0.5, by1 - 0.5], [bx0 - 0.5, by1 - 0.5]])
    rect_out = (P["M"][:2, :2] @ rect.T).T + P["M"][:2, 2]
    q_out = (P["Za"][:2, :2] @ q.T).T + P["Za"][:2, 2]
    dq, dr, inside = fields(q_out, rect_out, (H, W))
    por = portal_alpha(dq, dr, inside, P["p"], c.portal_feather_px, c.portal_falloff_px * (1 - P["bars"]),
                       an.noise, c.portal_noise_amp_px)
    alpha = np.maximum(scr_out, por) * inside
    # A fades to black wherever it still shows ("house lights down"): outside B's
    # rectangle this becomes the letterbox bars, inside it the soft edge of the portal
    a_w = (1 - alpha) * (1 - P["bars"])
    # where the zoomed A frame has no real pixels, fade to black instead of smearing the
    # replicated border (never happens on the r1/m2 pair; guards other anchors)
    cov = _warp(np.ones((H, W), np.float32), P["Za"], (W, H))
    uncovered = int(((1 - cov) * a_w > 0.02).sum())
    if uncovered:
        cov = cv2.GaussianBlur(cv2.erode(cov, np.ones((3, 3), np.uint8)), (0, 0), 1.5)
        a_w = a_w * cov
    out = to_lin(b_out) * alpha[..., None] + to_lin(a_out) * a_w[..., None]
    rgb = to_srgb(out)
    if debug:
        return rgb, {"alpha": alpha, "inside": inside, "portal": por, "a_uncovered_px": uncovered, **P}
    return rgb


def b_rect(an: Analysis) -> np.ndarray:
    bx0, by0, bx1, by1 = an.b_active
    return np.array([[bx0 - 0.5, by0 - 0.5], [bx1 - 0.5, by0 - 0.5], [bx1 - 0.5, by1 - 0.5], [bx0 - 0.5, by1 - 0.5]])


def _apply(M, pts):
    return (M[:2, :2] @ np.asarray(pts, np.float64).T).T + M[:2, 2]


def _compose_screen_push(an: Analysis, fr: Frame, P: dict, a: np.ndarray, q: np.ndarray, occ: np.ndarray,
                         debug: bool):
    """B lives only inside the phone screen (never spills past the bezel); the camera
    pushes in until the screen fills the frame. Screen area not covered by B's picture
    is black -- the phone's own letterbox, which becomes the final 72 px bars."""
    c = an.cfg
    W, H = c.size
    Z = P["Za"]
    k = _zoom_of(Z)
    interp = cv2.INTER_CUBIC if k > 1.05 else cv2.INTER_LINEAR
    a_out = _warp(a, Z, (W, H), border=cv2.BORDER_REPLICATE, interp=interp)
    # screen matte rasterised directly in output space (crisp at any zoom)
    q_out = _apply(Z, q)
    matte = screen.quad_matte(q_out, (H, W), c.corner_radius_px * k, np.asarray(c.inset_px, np.float64) * k,
                              c.matte_feather_px)
    occ_out = np.clip(_warp(occ, Z, (W, H), interp=cv2.INTER_LINEAR), 0, 1)
    scr = matte * (1 - occ_out)
    b = an.B[fr.j]
    if P["col"] > 1e-4:
        b = color.reinhard(b, an.col_src, an.col_dst, P["col"], tuple(c.std_ratio_clamp))
    b_out = _warp(b, P["M"], (W, H))
    rect_out = _apply(P["M"], b_rect(an))
    inside = np.clip(0.5 - screen.polygon_sdf(rect_out, np.arange(W), np.arange(H)), 0, 1).astype(np.float32)
    a_w = 1 - scr
    cov = _warp(np.ones((H, W), np.float32), Z, (W, H))
    uncovered = int(((1 - cov) * a_w > 0.02).sum())
    if uncovered:
        cov = cv2.GaussianBlur(cv2.erode(cov, np.ones((3, 3), np.uint8)), (0, 0), 1.5)
        a_w = a_w * cov
    out = to_lin(b_out) * (scr * inside)[..., None] + to_lin(a_out) * a_w[..., None]
    rgb = to_srgb(out)
    if debug:
        return rgb, {"alpha": scr * inside, "inside": inside, "portal": np.zeros_like(scr), "screen": scr,
                     "a_uncovered_px": uncovered, **P}
    return rgb


def _compose_dolly(an: Analysis, fr: Frame, P: dict, a: np.ndarray, q: np.ndarray, occ: np.ndarray, debug: bool):
    """Dolly toward the phone with B locked to A's background.

    background  : A (foreground inpainted where parallax uncovers it) through Z_bg
    foreground  : hand + arm + phone body through Z_fg (grows much faster)
    screen      : B through M = Z_bg . A (always aligned with the background); screen
                  area beyond B's picture shows A's background, dimming to black with
                  the bars curve so it ends as the letterbox
    """
    c = an.cfg
    W, H = c.size
    Zbg, Zfg = P["Za"], P["Zfg"]
    kbg, kfg = _zoom_of(Zbg), _zoom_of(Zfg)
    # blend in the clean plate only once the foreground has started to outgrow the background
    rel = float(np.clip((kfg / kbg - 1.0) / 0.05, 0, 1))
    r = rel * rel * (3 - 2 * rel)
    bg_src = a if r <= 0 else np.clip(a * (1 - r) + bg_plate(an, fr.tau) * r + 0.5, 0, 255).astype(np.uint8)
    a_bg = _warp(bg_src, Zbg, (W, H), border=cv2.BORDER_REPLICATE,
                 interp=cv2.INTER_CUBIC if kbg > 1.05 else cv2.INTER_LINEAR)
    a_fg = _warp(a, Zfg, (W, H), border=cv2.BORDER_REPLICATE,
                 interp=cv2.INTER_CUBIC if kfg > 1.05 else cv2.INTER_LINEAR)
    fga = np.clip(_warp(an.fg[fr.tau], Zfg, (W, H)), 0, 1)
    q_out = _apply(Zfg, q)
    matte = screen.quad_matte(q_out, (H, W), c.corner_radius_px * kfg, np.asarray(c.inset_px, np.float64) * kfg,
                              c.matte_feather_px)
    occ_out = np.clip(_warp(occ, Zfg, (W, H)), 0, 1)
    scr = matte * (1 - occ_out)
    fga = np.maximum(fga, scr)
    b = an.B[fr.j]
    if P["col"] > 1e-4:
        b = color.reinhard(b, an.col_src, an.col_dst, P["col"], tuple(c.std_ratio_clamp))
    b_out = _warp(b, P["M"], (W, H))
    rect_out = _apply(P["M"], b_rect(an))
    inside = np.clip(0.5 - screen.polygon_sdf(rect_out, np.arange(W), np.arange(H)), 0, 1).astype(np.float32)
    L_bg = to_lin(a_bg)
    content = to_lin(b_out) * inside[..., None] + L_bg * ((1 - inside) * (1 - P["bars"]))[..., None]
    out = content * scr[..., None] + to_lin(a_fg) * (fga - scr)[..., None] + L_bg * (1 - fga)[..., None]
    rgb = to_srgb(out)
    if debug:
        cov = _warp(np.ones((H, W), np.float32), Zbg, (W, H))
        uncovered = int(((1 - cov) * (1 - fga) > 0.02).sum())
        return rgb, {"alpha": scr * inside, "inside": inside, "portal": np.zeros_like(scr), "screen": scr,
                     "a_uncovered_px": uncovered, **P}
    return rgb


def render_portal(cfg: PortalConfig, out_dir: str | Path, log=print, debug: bool = True) -> dict:
    from . import audio, diagnostics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    an = analyze(cfg, log)
    W, H = cfg.size
    silent = out_dir / "portal_silent.mp4"
    alphas, frames_small, diffs, params = [], [], [], []
    prev = None
    with media.VideoWriter(str(silent), (W, H), cfg.fps, crf=cfg.crf) as wr:
        for fr in an.timeline:
            rgb, dbg = compose_frame(an, fr, debug=True)
            wr.write(rgb)
            if debug:
                alphas.append((dbg["alpha"] * 255).astype(np.uint8))
            frames_small.append(cv2.resize(rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
            if prev is not None:
                diffs.append(float(np.abs(rgb.astype(np.int16) - prev.astype(np.int16)).mean()))
            prev = rgb
            params.append({"t": fr.t, "tau": fr.tau, "j": fr.j, "phase": fr.phase, "u": fr.u,
                           **{k: float(dbg[k]) for k in ("z", "f", "w", "p", "col", "bars")},
                           "a_uncovered_px": dbg["a_uncovered_px"]})
            if fr.t % 20 == 0:
                log(f"  frame {fr.t}/{len(an.timeline)} ({fr.phase})")
    final = out_dir / "portal.mp4"
    if cfg.audio_mode == "mute":
        final.write_bytes(silent.read_bytes())
    else:
        audio.mux(str(silent), cfg, an.timeline, str(final))
    report = diagnostics.build_report(an, params, diffs, str(final))
    if debug:
        diagnostics.write_debug(an, out_dir, alphas, frames_small, params)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    log(f"wrote {final}")
    return report
