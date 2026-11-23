"""Per-frame features used by the cut search and the aligners.

* ``structure_maps``: Wang et al. (TVCG 2021)-inspired *prominent structure* band
  maps. Edge-preserving smoothing removes texture, then gradient magnitude is split
  into K orientation channels and blurred into bands. Correlating these channels
  compares *structure* (lines, arches, silhouettes) rather than texture/colour, so it
  is meaningful across two different worlds. (Our simplification: bilateral +
  guided smoothing instead of L0 smoothing; soft orientation binning instead of
  their cos-weighted correlation, which it approximates.)
* ``flow_stats``: within-clip OpenCV DIS optical flow statistics (motion magnitude,
  mean direction) for temporal-stability and motion-match terms (Netflix h4 idea).
"""
from __future__ import annotations

import cv2
import numpy as np

N_ORI = 4


def smooth_structure(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    for _ in range(2):
        g = cv2.bilateralFilter(g, d=7, sigmaColor=25, sigmaSpace=5)
    return g


def structure_maps(rgb: np.ndarray, n_ori: int = N_ORI, band_sigma: float = 2.5,
                   keep_frac: float = 0.15) -> np.ndarray:
    """Return float32 array (n_ori, H, W) of orientation-split structure band maps.

    Only the strongest ``keep_frac`` gradients survive (sparsity of *prominent*
    structures); each channel is L2-normalised so overall contrast does not matter.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = smooth_structure(gray)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    thr = np.quantile(mag, 1.0 - keep_frac)
    mag = np.where(mag >= thr, mag, 0.0)
    mag = mag / (np.quantile(mag[mag > 0], 0.9) + 1e-6) if (mag > 0).any() else mag
    mag = np.minimum(mag, 1.0)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # orientation, sign-invariant
    out = np.zeros((n_ori, *gray.shape), np.float32)
    for k in range(n_ori):
        c = k * np.pi / n_ori
        d = np.abs(((ang - c) + np.pi / 2) % np.pi - np.pi / 2)  # angular distance in [0, pi/2]
        w = np.clip(1.0 - d / (np.pi / n_ori), 0, 1)
        ch = cv2.GaussianBlur(mag * w, (0, 0), band_sigma)
        out[k] = ch
    return out


def edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = smooth_structure(gray).clip(0, 255).astype(np.uint8)
    v = np.median(g)
    return cv2.Canny(g, int(max(0, 0.66 * v)), int(min(255, 1.33 * v) + 1), L2gradient=True)


def flow_stats(frames: np.ndarray, width: int = 160) -> dict[str, np.ndarray]:
    """DIS flow between consecutive frames (i-1 -> i). Returns per-frame
    mean magnitude (fraction of frame width per frame) and mean flow vector."""
    n = len(frames)
    H0, W0 = frames.shape[1:3]
    h = max(8, int(round(width * H0 / W0)))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    mag = np.zeros(n)
    vec = np.zeros((n, 2))
    prev = None
    for i, f in enumerate(frames):
        g = cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            fl = dis.calc(prev, g, None)
            mag[i] = float(np.linalg.norm(fl, axis=2).mean()) / width
            vec[i] = fl.reshape(-1, 2).mean(0) / width
        prev = g
    if n > 1:
        mag[0], vec[0] = mag[1], vec[1]
    return {"mag": mag, "vec": vec}


def detect_circle(rgb: np.ndarray, keep: float = 0.12, n_pts: int = 4000, min_r_frac: float = 0.2,
                  seed: int = 0) -> dict | None:
    """Dominant circular anchor (wheel, porthole, moon, plate, clock ...), training-free.

    Radial-symmetry voting: every strong edge pixel votes along its gradient *normal*
    line (a rim's normals pass through the centre) and along its *tangent* line (spokes
    through the hub are tangent to themselves), so both rims and spokes accumulate at
    the hub. The centre is allowed anywhere in the frame; the circle itself may extend
    beyond the frame (a close-up bicycle wheel does). The radius is the strongest ring
    of radially-aligned edges (density per *visible* arc length).

    Returns dict(center=(x, y), radius, sharpness, coverage, reliable) in pixel units of
    ``rgb``, or None if the frame has no usable edges. ``reliable`` = sharp vote peak
    (>= 3.0 x median) and the ring covers >= 60% of its visible arc (calibrated on wheel
    vs. architecture footage, see README).
    """
    H, W = rgb.shape[:2]
    g = cv2.bilateralFilter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), 7, 25, 5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = max(float(np.quantile(mag, 1 - keep)), 1e-3)
    ys, xs = np.nonzero(mag >= thr)
    if len(xs) < 50:
        return None
    rng = np.random.default_rng(seed)
    if len(xs) > n_pts:
        idx = rng.choice(len(xs), n_pts, replace=False)
        xs, ys = xs[idx], ys[idx]
    w = mag[ys, xs] / mag[ys, xs].mean()
    ux, uy = gx[ys, xs] / mag[ys, xs], gy[ys, xs] / mag[ys, xs]
    L = int(np.hypot(W, H))
    t = np.arange(-L, L + 1, 1.0)
    t = t[np.abs(t) > 3]
    accs = []
    for dx, dy in ((ux, uy), (-uy, ux)):  # normal line (rims) and tangent line (spokes)
        X = np.rint(xs[:, None] + t[None] * dx[:, None]).astype(np.int64)
        Y = np.rint(ys[:, None] + t[None] * dy[:, None]).astype(np.int64)
        ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        a = np.bincount((Y * W + X)[ok], weights=np.broadcast_to(w[:, None], X.shape)[ok], minlength=H * W)
        accs.append(cv2.GaussianBlur(a.reshape(H, W).astype(np.float32), (0, 0), 2.0))
    acc_n, acc_t = accs
    acc = acc_n + acc_t
    cy, cx = np.unravel_index(int(np.argmax(acc)), acc.shape)
    sharp = float(acc.max() / (np.median(acc) + 1e-6))
    # rim evidence alone: a vanishing point (converging lines) only peaks in the tangent votes
    sharp_n = float(acc_n[cy, cx] / (np.median(acc_n) + 1e-6))
    # ring radius from radially aligned edges (all strong edges, not the subsample)
    ys2, xs2 = np.nonzero(mag >= thr)
    vx, vy = xs2 - cx, ys2 - cy
    rr = np.hypot(vx, vy) + 1e-6
    radial = np.abs((gx[ys2, xs2] * vx + gy[ys2, xs2] * vy) / (mag[ys2, xs2] * rr)) > 0.85
    rmax = int(np.hypot(max(cx, W - cx), max(cy, H - cy)))
    rmin = int(min_r_frac * min(H, W))
    if rmax <= rmin + 2:
        return None
    hist = np.bincount(rr[radial].astype(int), minlength=rmax + 2)[: rmax + 1].astype(float)
    hist = np.convolve(hist, np.ones(3), "same")
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False) + np.pi / 72
    radii = np.arange(rmax + 1)
    PX = cx + radii[:, None] * np.cos(ang)[None]
    PY = cy + radii[:, None] * np.sin(ang)[None]
    visb = (PX >= 0) & (PX < W) & (PY >= 0) & (PY < H)  # (r, 72) visible angular bins
    vis = visb.mean(1)
    arc = 2 * np.pi * radii * vis
    dens = np.where((radii >= rmin) & (vis >= 0.25) & (arc > 1), hist / np.maximum(arc, 1), 0.0)
    if dens.max() <= 0:
        return None
    th_bin = (np.degrees(np.arctan2(vy[radial], vx[radial])) % 360 // 5).astype(int)
    rsel = rr[radial]

    def coverage(r):
        near = np.abs(rsel - r) <= max(2.0, 0.05 * r)  # tolerant to mildly oblique (elliptical) rims
        hit = np.zeros(72, bool)
        hit[th_bin[near]] = True
        return float((hit & visb[r]).sum() / max(visb[r].sum(), 1))

    best = None
    for r in np.argsort(dens)[::-1][:8]:
        if dens[r] <= 0:
            continue
        cov = coverage(int(r))
        score = cov * np.sqrt(dens[r])
        if best is None or score > best[0]:
            best = (score, int(r), cov)
    _, r, cov = best
    return {"center": (float(cx), float(cy)), "radius": float(r), "sharpness": sharp, "rim_sharpness": sharp_n,
            "coverage": cov, "reliable": None}
