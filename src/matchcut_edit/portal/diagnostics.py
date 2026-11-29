"""Debug artefacts and the metrics report for the portal renderer."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import media
from . import anchor as anc


def _bgr(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2BGR)


def label(img, text, org=(6, 18), scale=0.5):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def overlay_for(an, zoom: int = 6) -> np.ndarray:
    """Tower overlay with crop/ROI centred on the configured anchor points."""
    ax, ay = an.cfg.anchor.a_pt
    bx, by = an.cfg.anchor.b_pt
    Ha, Wa = an.A.shape[1:3]
    Hb, Wb = an.B.shape[1:3]
    crop = (int(max(ax - 50, 0)), int(max(ay - 60, 0)), int(min(ax + 50, Wa)), int(min(ay + 80, Ha)))
    b_roi = (int(max(bx - 40, 0)), int(max(by - 45, 0)), int(min(bx + 40, Wb)), int(min(by + 125, Hb)))
    return anc.tower_overlay(an.A[0], an.B[an.cfg.anchor.b_ref_frame], an.H0, crop=crop, zoom=zoom, b_roi=b_roi)


def seam_metric(an) -> dict | None:
    """Tower right-edge residual across the phone's top edge (clip-specific ROIs from
    ``cfg.seam_check``; None when not configured)."""
    sc = an.cfg.seam_check
    if not sc:
        return None
    r0, r1 = sc["rows"]
    return anc.seam_residual(an.A[0], an.B[an.cfg.anchor.b_ref_frame], an.H0, rows=range(r0, r1),
                             b_roi=tuple(sc["b_roi"]), a_x=tuple(sc["a_x"]), sky_cols=tuple(sc["sky_cols"]))


def build_report(an, params, diffs, video_path) -> dict:
    from .render import frame_params

    cfg = an.cfg
    rep = {"a_frames": len(an.A), "a_dropped_duplicates": an.a_dropped, "b_frames": len(an.B),
           "b_active": list(map(int, an.b_active)), "n_out": len(an.timeline),
           "H0": an.H0.tolist(), "F": an.F.tolist()}
    last_push = max(f.t for f in an.timeline if f.phase == "push")
    Mend = frame_params(an, an.timeline[last_push])["M"]
    rep["end_M_minus_F_max"] = float(np.abs(Mend - an.F).max())
    # pixel check: the last push frame vs B placed by F on black (what the tail shows)
    from .render import b_rect, compose_frame, to_lin, to_srgb
    from .screen import polygon_sdf

    W, H = cfg.size
    fr = an.timeline[last_push]
    got = compose_frame(an, fr).astype(np.int16)
    ref_b = cv2.warpAffine(an.B[fr.j], an.F[:2], (W, H), flags=cv2.INTER_LINEAR)
    rect = (an.F[:2, :2] @ b_rect(an).T).T + an.F[:2, 2]
    ins = np.clip(0.5 - polygon_sdf(rect, np.arange(W), np.arange(H)), 0, 1)[..., None]
    ref = to_srgb(to_lin(ref_b) * ins).astype(np.int16)  # same linear-light edge coverage as the renderer
    dpx = np.abs(got - ref)
    rep["end_frame_vs_fullframe"] = {"mean_abs": float(dpx.mean()), "max_abs": int(dpx.max()),
                                     "px_over_8": int((dpx.max(2) > 8).sum())}
    rep["seam"] = seam_metric(an)
    rep["quad_failures"] = [i for i, d in enumerate(an.quad_info) if not d["ok"]]
    q = an.quads
    rep["quad_max_corner_step_px"] = float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0
    area = np.array([cv2.contourArea(qq.astype(np.float32)) for qq in q])
    rep["quad_area_max_rel_step"] = float(np.abs(np.diff(area) / area[:-1]).max()) if len(q) > 1 else 0.0
    rep["a_spire_ecc_min"] = float(min(an.S_info["spire_ecc"]))
    used_j = sorted({f.j for f in an.timeline if f.phase != "tail"})
    rep["b_tower_ecc_min_used"] = float(min(an.G_info["tower_ecc"][j] for j in used_j))
    d = np.array(diffs)
    med = float(np.median(d))
    rep["frame_diff_median"] = med
    rep["frame_diff_spikes"] = [{"t": i + 1, "diff": float(v)} for i, v in enumerate(d) if v > 3 * med]
    rep["a_uncovered_px_max"] = int(max(p["a_uncovered_px"] for p in params))
    rep["params"] = params
    try:
        rep["output"] = media.probe_output(video_path)
        rep["output"]["has_audio"] = media.probe(video_path).has_audio
    except Exception as e:  # pragma: no cover
        rep["output"] = {"error": str(e)}
    return rep


def write_debug(an, out_dir: Path, alphas, frames_small, params) -> None:
    cfg = an.cfg
    W, H = cfg.size
    d = out_dir / "debug"
    d.mkdir(exist_ok=True)
    # anchor overlay
    cv2.imwrite(str(d / "tower_overlay.png"), _bgr(overlay_for(an)))
    # quad overlay video
    with media.VideoWriter(str(d / "quad_overlay.mp4"), (W, H), cfg.fps, crf=20) as wr:
        for i, f in enumerate(an.A):
            g = f.copy()
            cv2.polylines(g, [np.round(an.quads[i] * 4).astype(np.int32)], True, (255, 0, 0), 1, cv2.LINE_AA, shift=2)
            wr.write(label(g, f"A {i}"))
    # alpha video
    with media.VideoWriter(str(d / "alpha.mp4"), (W, H), cfg.fps, crf=20) as wr:
        for a in alphas:
            wr.write(np.repeat(a[..., None], 3, 2))
    # contact sheet over the timeline
    n = len(frames_small)
    idx = sorted(set(np.linspace(0, n - 1, 16).round().astype(int)))
    tiles = [label(frames_small[i].copy(), f"t{i} {params[i]['phase']} u{params[i]['u']:.2f}", scale=0.4)
             for i in idx]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]
    cv2.imwrite(str(d / "contact_sheet.jpg"), _bgr(np.vstack(rows)))
    # curves plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [p["t"] / cfg.fps for p in params]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for k in ("z", "f", "w", "p", "col", "bars"):
        ax[0].plot(t, [p[k] for p in params], label=k)
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].set_ylabel("curve")
    ax[1].plot(t, [p["tau"] for p in params], label="A frame (tau)")
    ax[1].plot(t, [p["j"] for p in params], label="B frame (j)")
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(d / "curves.png", dpi=110)
    plt.close(fig)
