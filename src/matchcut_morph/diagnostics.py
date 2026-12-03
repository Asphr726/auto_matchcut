"""Diagnostics for the morph renderer: contact sheet, correspondences, mask/mesh preview,
human-readable report."""
from __future__ import annotations

import json

import cv2
import numpy as np

from . import media


def _fit_w(img, w):
    h = int(round(img.shape[0] * w / img.shape[1]))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _label(img, text, scale=0.55):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 12 + int(9.5 * len(text) * scale / 0.55)), 24), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _contour(img, m, color, thick=2):
    cs, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, thick, cv2.LINE_AA)
    return img


def _conf_color(c):
    c = float(np.clip(c, 0, 1))
    return (int(255 * (1 - c)), int(255 * c), 60)


def contact_sheet(ctx, path):
    tl = ctx.tl
    pw = 420
    fa = ctx.fa[ctx.win_a.index(tl.anchor_a)]
    fb = ctx.fb[ctx.win_b.index(tl.anchor_b)]
    row1 = [_label(_fit_w(fa, pw), "A anchor (last frame)")]
    if ctx.ma is not None:
        ma = ctx.ma[ctx.win_a.index(tl.anchor_a)]
        mb = ctx.mb[ctx.win_b.index(tl.anchor_b)]
        a_ = _contour(fa.copy(), ma, (255, 60, 60), 3)
        b_ = _contour(fb.copy(), mb, (60, 220, 255), 3)
        ov = (0.5 * fa.astype(np.float32) + 0.5 * fb.astype(np.float32)).astype(np.uint8)
        ov = _contour(_contour(ov, ma, (255, 60, 60), 3), mb, (60, 220, 255), 3)
        row1 = [_label(_fit_w(a_, pw), "A anchor + mask"), _label(_fit_w(b_, pw), "B anchor (aligned) + mask"),
                _label(_fit_w(ov, pw), "aligned overlay (A red, B cyan)")]
    else:
        row1.append(_label(_fit_w(fb, pw), "B anchor (aligned)"))
    row2 = [_label(_fit_w(ctx.keyframes[q], pw), f"{ctx.keyframe_label} u={q:.2f}") for q in sorted(ctx.keyframes)]
    W = max(len(row1), len(row2)) * pw
    rows = []
    for r in (row1, row2):
        if not r:
            continue
        im = np.concatenate(r, 1)
        if im.shape[1] < W:
            im = np.concatenate([im, np.zeros((im.shape[0], W - im.shape[1], 3), np.uint8)], 1)
        rows.append(im)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


def correspondences(ctx, path):
    tl, lm = ctx.tl, ctx.lm
    fa = ctx.fa[ctx.win_a.index(tl.anchor_a)].copy()
    fb = ctx.fb[ctx.win_b.index(tl.anchor_b)].copy()
    H, W = fa.shape[:2]
    canvas = np.concatenate([fa, fb], 1)
    th = max(1, int(round(H / 540)))
    for i in range(lm.n):
        col = _conf_color(lm.conf[i])
        pa = tuple(np.rint(lm.pa[i]).astype(int))
        pb = tuple(np.rint(lm.pb[i] + [W, 0]).astype(int))
        r = 3 * th if lm.kind[i] in ("contour", "center", "manual") else 2 * th
        cv2.circle(canvas, pa, r, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, pb, r, col, -1, cv2.LINE_AA)
    cid = lm.contour_ids()
    for n, i in enumerate(cid):
        if n % 4 == 0:
            cv2.line(canvas, tuple(np.rint(lm.pa[i]).astype(int)), tuple(np.rint(lm.pb[i] + [W, 0]).astype(int)),
                     _conf_color(lm.conf[i]), 1, cv2.LINE_AA)
        if n % 8 == 0:
            for P, off in ((lm.pa, 0), (lm.pb, W)):
                q = tuple(np.rint(P[i] + [off + 5, -5]).astype(int))
                cv2.putText(canvas, str(int(lm.cidx[i])), q, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * th, (255, 255, 0), th,
                            cv2.LINE_AA)
    txt = (f"{lm.n} landmarks, {'structured polar' if lm.star else 'delaunay'} mesh, residual "
           f"{lm.stats['shape_residual']:.3f}, mean conf {lm.stats['mean_confidence']:.2f} (green=high, red=low)")
    canvas = _label(canvas, txt, 0.5 * th)
    canvas = _fit_w(canvas, min(canvas.shape[1], 2400))
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def masks_preview(ctx, path):
    tl, mesh = ctx.tl, ctx.mesh
    pw = 480
    first = None
    wr = None
    try:
        for k in range(tl.n):
            pa, pb = ctx.win_a.index(tl.a_idx[k]), ctx.win_b.index(tl.b_idx[k])
            panels = []
            for f, m, P, name in ((ctx.fa[pa], ctx.ma[pa], ctx.tr_a.points[pa], "A"),
                                  (ctx.fb[pb], ctx.mb[pb], ctx.tr_b.points[pb], "B")):
                im = f.astype(np.float32)
                im = (im * (0.55 + 0.45 * m[..., None]) + np.array([0, 60, 0]) * m[..., None]).clip(0, 255).astype(np.uint8)
                for p in P:
                    cv2.circle(im, tuple(np.rint(p).astype(int)), 2, (255, 230, 0), -1)
                panels.append(_label(_fit_w(im, pw), f"{name} frame {tl.a_idx[k] if name == 'A' else tl.b_idx[k]}"))
            PM = dict(ctx.preview).get(k)
            mid = np.zeros_like(ctx.fa[pa])
            if PM is not None:
                bad = ctx.invalid_tris.get(k)
                for t, tri in enumerate(mesh.tris):
                    pts = np.rint(PM[tri]).astype(np.int32)
                    col = (255, 40, 40) if bad is not None and bad[t] else (90, 160, 255)
                    cv2.polylines(mid, [pts], True, col, 1, cv2.LINE_AA)
            panels.append(_label(_fit_w(mid, pw), f"mesh u={tl.u[k]:.2f}" + (" INVALID" if k in ctx.invalid_tris else "")))
            frame = np.concatenate(panels, 1)
            if frame.shape[0] % 2:
                frame = frame[:-1]
            if wr is None:
                wr = media.VideoWriter(str(path), (frame.shape[1], frame.shape[0]), min(ctx.fps, 12), crf=20)
            wr.write(np.ascontiguousarray(frame))
    finally:
        if wr is not None:
            wr.close()


def write_all(ctx):
    out = ctx.out
    written = []
    if ctx.keyframes:
        contact_sheet(ctx, out / "contact_sheet.png")
        written.append("contact_sheet.png")
    if ctx.lm is not None and ctx.fa is not None:
        correspondences(ctx, out / "correspondences.png")
        written.append("correspondences.png")
    if ctx.lm is not None and ctx.ma is not None:
        masks_preview(ctx, out / "masks_preview.mp4")
        written.append("masks_preview.mp4")
    ctx.report["diagnostics"] = written


def write_markdown(ctx):
    r = ctx.report
    tl = r["timeline"]
    lines = [f"# Morph report: {r['pair_id']}", ""]
    lines.append(f"- Foreground: **{r['foreground_mode']}**" + (f" (pair fallback: {r['pair_fallback']})" if r["pair_fallback"] else ""))
    lines.append(f"- Overlap: {tl['n']} frames = {tl['duration_s']:.2f}s at {tl['fps']:g} fps"
                 + (" (shortened)" if tl["shortened"] else ""))
    lines.append(f"- A frames {tl['a_idx'][0]}..{tl['a_idx'][-1]} (anchor {tl['anchor_a']}), "
                 f"B frames {tl['b_idx'][0]}..{tl['b_idx'][-1]} (anchor {tl['anchor_b']}); "
                 f"pure A {len(tl['pure_a'])} frames, pure B {len(tl['pure_b'])} frames, total {tl['total_frames']}")
    al = r.get("alignment", {})
    lines.append(f"- Alignment: B scale x{al.get('scale_b', 1):.3f}, A push x{al.get('push_a', 1):.3f}, "
                 f"residual offset {al.get('residual_offset_px', 0) or 0:.1f}px (absorbed by the morph)")
    if r.get("correspondence"):
        c = r["correspondence"]
        lines.append(f"- Correspondence: {c['n_landmarks']} landmarks, star-convex={c['star_convex']}, "
                     f"shape residual {c['shape_residual']:.3f}, mean confidence {c['mean_confidence']:.2f}")
    if r.get("mesh"):
        lines.append(f"- Mesh: {r['mesh']['kind']}, {r['mesh']['n_triangles']} triangles, "
                     f"invalid frames {len(r['mesh']['invalid_frames'])}")
    lines += ["", "| variant | status | rendered as | reason |", "|---|---|---|---|"]
    for v, s in r["variants"].items():
        lines.append(f"| {s['path']} | {s['status']} | {s['rendered_as']} | {s['reason'] or '-'} |")
    if r["warnings"] or r["fallback_reasons"]:
        lines += ["", "## Warnings / fallback reasons", ""] + [f"- {w}" for w in r["warnings"] + r["fallback_reasons"]]
    lines += ["", f"Diagnostics: {', '.join(r.get('diagnostics', []))}", ""]
    (ctx.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
