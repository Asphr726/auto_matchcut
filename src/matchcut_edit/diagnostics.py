"""Diagnostic figures + report files (spec §2 required outputs)."""
from __future__ import annotations

import json
import math

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import features as F  # noqa: E402
from . import geometry as G  # noqa: E402
from . import media  # noqa: E402
from .render import read_active, warp  # noqa: E402


def _edges_overlay(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A's structure in red, B's in cyan, on a dark background (yellow/white = overlap)."""
    ea = cv2.dilate(F.edge_map(a), np.ones((2, 2), np.uint8))
    eb = cv2.dilate(F.edge_map(b), np.ones((2, 2), np.uint8))
    out = np.zeros_like(a)
    out[..., 0] = ea
    out[..., 1] = eb
    out[..., 2] = eb
    return out


def _label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


_FRAME_CACHE: dict = {}


def _frame(path, fps, crop, i):
    key = (path, fps, tuple(crop), i)
    if key not in _FRAME_CACHE:
        _FRAME_CACHE[key] = read_active(path, fps, crop, i, i + 1)[0]
    return _FRAME_CACHE[key]


def frame_pair(cfg, i, j, R, geom, width=640, push=1.0):
    canvas = geom["plan"].canvas_wh
    fa = _frame(cfg.video_a, cfg.edit.output_fps, geom["crop_a"], i)
    fb = _frame(cfg.video_b, cfg.edit.output_fps, geom["crop_b"], j)
    Z = G.similarity_about((canvas[0] / 2, canvas[1] / 2), math.log(max(push or 1.0, 1.0)))
    A = warp(fa, G.compose(Z, G.cover_fit((fa.shape[1], fa.shape[0]), canvas)), canvas)
    bb = G.cover_fit((fb.shape[1], fb.shape[0]), canvas)
    Braw = warp(fb, bb, canvas)
    Bal = warp(fb, G.compose(Z, R, bb), canvas)
    size = (width, int(round(width * canvas[1] / canvas[0])))
    rs = lambda x: cv2.resize(x, size, interpolation=cv2.INTER_AREA)  # noqa: E731
    return rs(A), rs(Braw), rs(Bal)


def _draw_circle(img, c, M, canvas, color):
    """Draw a canvas-space circle anchor (mapped through M) on a downscaled panel."""
    if not c:
        return img
    img = img.copy()
    k = img.shape[1] / canvas[0]
    ctr = G.apply(M, [c["center"]])[0] * k
    r = c["radius"] * math.exp(G.SimParams.of(M).log_s) * k
    cv2.circle(img, (int(round(ctr[0])), int(round(ctr[1]))), int(round(r)), color, 2, cv2.LINE_AA)
    cv2.drawMarker(img, (int(round(ctr[0])), int(round(ctr[1]))), color, cv2.MARKER_CROSS, 18, 2)
    return img


def selected_cut_frames(path, cfg, cut, geom):
    A, Braw, Bal = frame_pair(cfg, cut.frame_index_a_last, cut.frame_index_b_first, cut.transform_b_to_a, geom,
                              push=cut.push_in)
    p = G.decompose(cut.transform_b_to_a)
    anc = (cut.score_terms or {}).get("anchors") or {}
    if anc.get("circle_a") or anc.get("circle_b"):
        canvas = geom["plan"].canvas_wh
        Z = G.similarity_about(((canvas[0] - 1) / 2, (canvas[1] - 1) / 2), math.log(max(cut.push_in or 1.0, 1.0)))
        A = _draw_circle(A, anc.get("circle_a"), Z, canvas, (255, 60, 60))           # A anchor: red
        Braw = _draw_circle(Braw, anc.get("circle_b"), G.identity(), canvas, (0, 230, 255))
        Bal = _draw_circle(Bal, anc.get("circle_a"), Z, canvas, (255, 60, 60))       # target (A's anchor)
        Bal = _draw_circle(Bal, anc.get("circle_b"), G.compose(Z, cut.transform_b_to_a), canvas, (0, 230, 255))
    row1 = np.hstack([_label(A, f"A last frame #{cut.frame_index_a_last} ({cut.time_a_s:.2f}s) push-in x{cut.push_in:.3f}"),
                      _label(Braw, f"B first frame #{cut.frame_index_b_first} ({cut.time_b_s:.2f}s) raw framing")])
    row2 = np.hstack([_label(Bal, f"B aligned  s={math.exp(p[0]):.3f} rot={math.degrees(p[1]):.1f}deg "
                                  f"t=({p[2]:.0f},{p[3]:.0f})px"),
                      _label(_edges_overlay(A, Bal), "structure overlay: A red / B-aligned cyan / overlap white")])
    row3 = np.hstack([_label(_edges_overlay(A, Braw), "structure overlay before alignment"),
                      _label(cv2.addWeighted(A, 0.5, Bal, 0.5, 0), "50/50 blend A + B aligned")])
    cv2.imwrite(path, cv2.cvtColor(np.vstack([row1, row2, row3]), cv2.COLOR_RGB2BGR))


def contact_sheet(path, cfg, cut, geom, width=384):
    rows = []
    for k, c in enumerate(cut.top_candidates[:5]):
        A, Braw, Bal = frame_pair(cfg, c["frame_a"], c["frame_b"], np.asarray(c["transform"]), geom, width,
                                  push=c.get("push_in") or 1.0)
        p = G.decompose(np.asarray(c["transform"]))
        rows.append(np.hstack([
            _label(A, f"#{k + 1} A {c['time_a_s']:.2f}s  cost={c['cost']:.3f}"),
            _label(Braw, f"B {c['time_b_s']:.2f}s raw"),
            _label(Bal, f"B aligned ({c['method']}) s={math.exp(p[0]):.2f}"),
            _label(_edges_overlay(A, Bal), "overlay"),
        ]))
    cv2.imwrite(path, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def transform_timeline(path, meta_release, fps, hold_s, release_s):
    log = meta_release["path_log"]
    P = np.asarray(log["params"])
    t = np.arange(len(P)) / fps
    w = np.asarray(log["weight_native"])
    if len(w):  # actual hold/release (the release may have been shortened to fit B's shot)
        k0 = int(np.argmax(w > 0)) if (w > 0).any() else len(w)
        k1 = int(np.argmax(w >= 1)) + 1 if (w >= 1).any() else len(w)
        hold_s, release_s = k0 / fps, (k1 - k0) / fps
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    ax = ax.ravel()
    series = [(np.exp(P[:, 0]), "scale"), (np.degrees(P[:, 1]), "rotation (deg)"),
              (P[:, 2], "tx (canvas px)"), (P[:, 3], "ty (canvas px)")]
    for a, (y, name) in zip(ax, series):
        a.plot(t, y, color="#1f4e8c", lw=2)
        a.axvspan(0, hold_s, color="#f2c14e", alpha=0.25, label="hold (locked)")
        a.axvspan(hold_s, hold_s + release_s, color="#7fb3d5", alpha=0.25, label="release")
        a.set_title(name, fontsize=10)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="best")
    for a in ax[2:]:
        a.set_xlabel("time after cut (s)")
    fig.suptitle("Anchor-Lock & Release: B transform vs time (identity = native framing)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cost_surface(path, cut, fps):
    s = cut.cost_surface
    if not s:
        return False
    C = np.asarray(s["cost"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ta = np.asarray(s["a_frames"]) / fps
    tb = np.asarray(s["b_frames"]) / fps
    im = ax.imshow(C, origin="lower", aspect="auto", cmap="viridis_r",
                   extent=[tb[0], tb[-1], ta[0], ta[-1]] if len(tb) > 1 and len(ta) > 1 else None)
    ax.scatter([cut.time_b_s], [cut.time_a_s], marker="*", s=180, c="red", edgecolor="white", label="chosen cut")
    for c in cut.top_candidates[1:]:
        ax.scatter([c["time_b_s"]], [c["time_a_s"]], marker="o", s=40, facecolor="none", edgecolor="white")
    ax.set_xlabel("B in-point (s)")
    ax.set_ylabel("A out-point (s)")
    ax.set_title("cut cost over candidate pairs (lower = better; blank = pruned)")
    fig.colorbar(im, ax=ax, label="cost E")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def write_reports(out_dir, report: dict):
    with open(f"{out_dir}/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    c = report["cut"]
    p = report["transform"]["params"]
    lines = [
        f"# Match-cut report: {report['pair_id']}",
        "",
        f"- A: `{report['video_a']}` -> last frame **#{c['frame_index_a_last']}** ({c['time_a_s']:.3f}s)",
        f"- B: `{report['video_b']}` -> first frame **#{c['frame_index_b_first']}** ({c['time_b_s']:.3f}s)",
        f"- Alignment ({report['transform']['method']}): scale {p['scale']:.3f}, rotation {p['rotation_deg']:.2f} deg, "
        f"shift ({p['tx']:.1f}, {p['ty']:.1f}) px on the {report['canvas'][0]}x{report['canvas'][1]} canvas",
        f"- Push-in at the cut (A's end and B's start, about the canvas centre): x{report['transform']['push_in']:.3f} "
        f"-> B's effective zoom x{report['transform']['effective_b_scale_at_cut']:.3f}, "
        f"crop fraction {report['transform']['crop_fraction_at_cut']:.1%}",
        f"- Cost E = {c['cost']:.3f}; confidence (heuristic, not a probability): **{c['confidence_label']}**",
        f"- Fallback: {c['fallback_reason'] or 'none'}",
        f"- Models used: {', '.join(report['models_used']) or 'none (classical only)'}",
        f"- Runtime: search {report['runtime']['search_s']:.1f}s, render {report['runtime']['render_s']:.1f}s",
        "",
        "## Score terms (lower = better, null = not measurable -> weight renormalised)",
        "",
        "| term | value |", "|---|---|",
    ]
    for k, v in c["score_terms"].items():
        if isinstance(v, (int, float)) or v is None:
            lines.append(f"| {k} | {'null' if v is None else f'{v:.3f}'} |")
    lines += ["", "## Outputs", ""]
    for k, v in report["outputs"].items():
        fb = " (fallback)" if v.get("fallback") else ""
        lines.append(f"- `{k}`: {v.get('path')}{fb} {v.get('note', '')}")
    lines += ["", "## Top candidates", "", "| # | A (s) | B (s) | cost | method |", "|---|---|---|---|---|"]
    for k, t in enumerate(report["top_candidates"]):
        lines.append(f"| {k + 1} | {t['time_a_s']:.2f} | {t['time_b_s']:.2f} | {t['cost']:.3f} | {t['method']} |")
    if report.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    with open(f"{out_dir}/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
