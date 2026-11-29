"""Cross-clip anchor H0 (B reference frame -> A frame 0) and its diagnostics.

The two clips share one landmark: Sather Tower. In A only the spire and top band
show above the phone; B shows the whole tower. H0 is a similarity whose scale is set
by the tower *width* at the top band (what the eye compares across the phone's top
edge), and whose translation puts B's corner-pinnacle line on A's. Values come from
``calibrate`` crops (pixel grids) and are checked by ``tower_overlay`` /
``seam_residual``.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def similarity_from_anchor(scale: float, rot_deg: float, b_pt, a_pt) -> np.ndarray:
    th = math.radians(rot_deg)
    A = scale * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    H = np.eye(3)
    H[:2, :2] = A
    H[:2, 2] = np.asarray(a_pt, np.float64) - A @ np.asarray(b_pt, np.float64)
    return H


def fit_similarity(b_pts, a_pts, weights=None) -> np.ndarray:
    """Weighted least-squares similarity b -> a (Umeyama, no reflection)."""
    P = np.asarray(b_pts, np.float64)
    Q = np.asarray(a_pts, np.float64)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, np.float64)
    w = w / w.sum()
    mp, mq = w @ P, w @ Q
    Pc, Qc = P - mp, Q - mq
    C = (Qc * w[:, None]).T @ Pc
    U, Sg, Vt = np.linalg.svd(C)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(Sg) @ D) / (w @ (Pc ** 2).sum(1))
    H = np.eye(3)
    H[:2, :2] = s * R
    H[:2, 2] = mq - s * R @ mp
    return H


def b_tower_mask(b_rgb: np.ndarray, roi) -> np.ndarray:
    """B's tower against its deep-blue sky: r - b > -20 inside ``roi``."""
    f = b_rgb.astype(np.int16)
    m = ((f[..., 0] - f[..., 2]) > -20).astype(np.uint8) * 255
    x0, y0, x1, y1 = roi
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = m[y0:y1, x0:x1]
    return out


def a_nonsky(a_rgb: np.ndarray, roi, ref_cols) -> np.ndarray:
    """Distance of A pixels from the per-row sky colour (sampled in ``ref_cols``)."""
    x0, y0, x1, y1 = roi
    c = a_rgb[y0:y1, x0:x1].astype(np.float32)
    sky = np.median(a_rgb[y0:y1, ref_cols[0]:ref_cols[1]].astype(np.float32), axis=1)[:, None, :]
    return np.linalg.norm(c - sky, axis=2)


def right_edge_profile(mask: np.ndarray, rows, x_lo: int, x_hi: int) -> np.ndarray:
    """Sub-pixel x of the right-most 50% falling crossing per row (NaN if none)."""
    out = []
    for y in rows:
        p = mask[y, x_lo:x_hi].astype(np.float32)
        p = p / max(float(p.max()), 1e-6)
        idx = np.where((p[:-1] >= 0.5) & (p[1:] < 0.5))[0]
        if len(idx) == 0:
            out.append(np.nan)
            continue
        k = idx[-1]
        x = k + (p[k] - 0.5) / max(p[k] - p[k + 1], 1e-6)
        out.append(x_lo + x)
    return np.array(out)


def seam_residual(a0: np.ndarray, b_ref: np.ndarray, H0: np.ndarray, rows=range(164, 183),
                  b_roi=(230, 130, 310, 300), a_x=(570, 598), sky_cols=(612, 640)) -> dict:
    """Right-edge disagreement (px, in A) between A's tower top band and B's tower
    mapped by H0 on the rows just above the phone (the left edge is hidden by the
    thumb). Positive = A's edge lies right of B's."""
    Hh, Ww = a0.shape[:2]
    bm = cv2.warpPerspective(b_tower_mask(b_ref, b_roi), H0, (Ww, Hh), flags=cv2.INTER_LINEAR)
    ns = np.zeros((Hh, Ww), np.float32)
    x0, x1 = a_x
    y0, y1 = min(rows), max(rows) + 1
    d = a_nonsky(a0, (x0, y0, x1, y1), sky_cols)
    ns[y0:y1, x0:x1] = np.clip((d - 6) / 12, 0, 1)
    ea = right_edge_profile(ns, rows, x0, x1)
    eb = right_edge_profile(bm.astype(np.float32), rows, x0, x1)
    r = ea - eb
    r = r[np.isfinite(r)]
    if not len(r):
        return {"n": 0}
    return {"rows": [int(min(rows)), int(max(rows))], "n": int(len(r)),
            "mean_abs_px": float(np.mean(np.abs(r))), "max_abs_px": float(np.max(np.abs(r))),
            "mean_signed_px": float(np.mean(r))}


def tower_overlay(a0: np.ndarray, b_ref: np.ndarray, H0: np.ndarray, crop=(540, 100, 640, 240), zoom: int = 6,
                  b_roi=(230, 130, 310, 300)) -> np.ndarray:
    """A crop with B's warped tower outline (red) -- the anchor sanity image."""
    Hh, Ww = a0.shape[:2]
    bm = cv2.warpPerspective(b_tower_mask(b_ref, b_roi), H0, (Ww, Hh))
    x0, y0, x1, y1 = crop
    c = cv2.resize(a0[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(bm[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    e = cv2.Canny((m > 127).astype(np.uint8) * 255, 50, 150) > 0
    c[e] = (255, 0, 0)
    return c
