"""Within-video landmark propagation.

Landmarks are matched across videos once (at the anchors); here each set is carried
through its own clip:

* At every step, trackable texture *inside* the subject (``goodFeaturesToTrack`` in
  the polygon of the current contour landmarks) is followed to the next frame with
  pyramidal Lucas-Kanade and a forward-backward consistency check (< 1 px).
* The step deformation is a robust affine (RANSAC) plus a regularised thin-plate-spline
  residual fitted on those tracks. Applying it to *all* landmarks (contour points have
  little texture of their own) keeps their identities and cyclic order.
* Too few features -> dense DIS optical flow (within the clip only) moves landmarks.
* Savitzky-Golay smoothing in time, with the anchor frame kept exact.
* Optional externally supplied per-frame masks (sequence / SAM 2): contour landmarks
  snap (bounded) to that mask's boundary; rings follow their contour point.

Masks for every frame are then obtained by warping the anchor mask through the same
fixed mesh, so mesh coverage and mask agree by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.signal import savgol_filter

LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass
class PointTracks:
    frames: list[int]              # source frame indices (window)
    points: np.ndarray             # (T, L, 2)
    confidence: np.ndarray         # (T,)
    method: list[str]              # per frame: anchor | features | flow | gap
    anchor_pos: int                # position of the anchor in ``frames``
    stats: dict = field(default_factory=dict)

    def at(self, frame_idx: int) -> np.ndarray:
        return self.points[self.frames.index(frame_idx)]


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)


def _fit_deformation(src, dst, query, smoothing, thr=2.0, max_tps=400):
    """Robust affine (RANSAC) + thin-plate-spline residual fitted on the consistent samples.

    Returns (mapped query points, support): ``support`` is the fraction of samples the smooth
    model explains within ``thr`` px, i.e. how well one smooth deformation describes the step
    (an articulated subject keeps a high support even when a single affine does not)."""
    A, inl = cv2.estimateAffine2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.RANSAC,
                                  ransacReprojThreshold=float(thr), maxIters=2000, confidence=0.995)
    if A is None:
        return None, 0.0
    aff = lambda P: P @ A[:, :2].T + A[:, 2]
    res = dst - aff(src)
    rn = np.linalg.norm(res, axis=1)
    # samples for the residual field: everything not grossly inconsistent with its neighbourhood
    # (articulated parts move away from the global affine but coherently)
    keep = rn < max(4.0 * thr, 3.0 * float(np.median(rn)) + thr)
    out = aff(query)
    pred = aff(src)
    if keep.sum() >= 10:
        from scipy.interpolate import RBFInterpolator

        idx = np.flatnonzero(keep)
        if len(idx) > max_tps:
            idx = idx[np.linspace(0, len(idx) - 1, max_tps).astype(int)]
        s, r = src[idx], res[idx]
        lim = 1.5 * np.abs(r).max() + 0.5
        rbf = RBFInterpolator(s, r, kernel="thin_plate_spline", smoothing=smoothing * len(s), degree=1)
        out = out + np.clip(rbf(query), -lim, lim)
        pred = pred + np.clip(rbf(src), -lim, lim)
    support = float((np.linalg.norm(pred - dst, axis=1) < thr).mean())
    return out, support


def _dense_samples(fl, bl, region, n_target=500, fb_thresh=1.0):
    """Grid samples inside ``region`` moved by forward flow, kept when forward-backward consistent."""
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    stride = max(2, int(np.sqrt(len(xs) / n_target)))
    sel = (xs % stride == 0) & (ys % stride == 0)
    p0 = np.stack([xs[sel], ys[sel]], 1).astype(np.float32)
    d = fl[p0[:, 1].astype(int), p0[:, 0].astype(int)]
    p1 = p0 + d
    H, W = region.shape
    qx = p1[:, 0:1].astype(np.float32)
    qy = p1[:, 1:2].astype(np.float32)
    bx = cv2.remap(bl[..., 0], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    by = cv2.remap(bl[..., 1], qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    err = np.hypot(d[:, 0] + bx, d[:, 1] + by)
    ok = (err < fb_thresh) & (p1[:, 0] >= 0) & (p1[:, 0] < W) & (p1[:, 1] >= 0) & (p1[:, 1] < H)
    return p0[ok].astype(float), p1[ok].astype(float)


def _unflip(Pt, tris, tm, weights, max_iter=60, min_area=0.25, max_cond=400.0):
    """Smallest-move repair: for each bad triangle push one vertex across (or away from) the
    opposite edge to a safe height. The vertex needing the cheapest move is chosen (outer
    ring vertices are cheaper to move than contour / face vertices)."""
    from .mesh import bad_triangles

    Pt = Pt.copy()
    for _ in range(max_iter):
        bad = np.flatnonzero(bad_triangles(tm, Pt, min_area, max_cond))
        if not len(bad):
            return Pt, True
        for ti in bad:
            tri = tris[ti]
            best = None
            emax = max(np.linalg.norm(Pt[tri[i]] - Pt[tri[(i + 1) % 3]]) for i in range(3))
            for i in range(3):
                v, a, b = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
                e = Pt[b] - Pt[a]
                base = float(np.linalg.norm(e))
                if base < 1e-6:
                    continue
                n = np.array([-e[1], e[0]]) / base        # left normal of a->b (positive side for v)
                h = float(np.dot(Pt[v] - Pt[a], n))
                h_t = max(1.0, 2.0 * emax ** 2 / (0.75 * max_cond * base), 2.5 * min_area / base)
                cost = (h_t - h) * weights[v]
                if best is None or cost < best[0]:
                    best = (cost, v, n * (h_t - h))
            if best is not None and best[0] > 0:
                Pt[best[1]] += best[2]
    return Pt, not bad_triangles(tm, Pt, min_area, max_cond).any()


def repair_folds(P, anchor_points, tris, anchor_pos, max_iter=40, weights=None):
    """Remove inverted / degenerate triangles from tracked geometry with minimal moves.

    Each offending vertex is pulled (a per-vertex blend growing in small steps) toward where
    the *local* motion of its healthy neighbours puts it: an affine fitted from the anchor to
    the current positions of its two-ring. A locally affine image of a fold-free anchor
    neighbourhood is fold-free, and unlike a global fit it respects articulated motion.
    Returns (points, {frame position: max displacement px})."""
    from .mesh import bad_triangles

    P = P.copy()
    fixed = {}
    tm = _TriMesh(tris)
    L = P.shape[1]
    ring1 = [set() for _ in range(L)]
    for t in tris:
        for a in t:
            ring1[a].update(int(b) for b in t)
    ring2 = [set().union(*(ring1[n] for n in ring1[v])) if ring1[v] else set() for v in range(L)]
    for t in range(P.shape[0]):
        if t == anchor_pos:
            continue
        bad = bad_triangles(tm, P[t])
        if not bad.any():
            continue
        w = np.ones(L) if weights is None else weights
        cand, ok = _unflip(P[t], tris, tm, w)
        if ok:
            fixed[t] = float(np.linalg.norm(cand - P[t], axis=1).max())
            P[t] = cand
            continue
        orig = P[t].copy()
        Mg, _ = cv2.estimateAffine2D(anchor_points.astype(np.float32), orig.astype(np.float32), method=cv2.LMEDS)
        target = orig.copy()
        alpha = np.zeros(L)
        for _ in range(max_iter):
            verts = np.unique(tris[bad].ravel())
            bad_v = set(int(v) for v in verts)
            for v in verts:
                if alpha[v] == 0:   # first time: compute its local target
                    nb = np.array(sorted(ring2[v] - bad_v - {int(v)}), int)
                    M = None
                    if len(nb) >= 4:
                        M, _ = cv2.estimateAffine2D(anchor_points[nb].astype(np.float32), orig[nb].astype(np.float32),
                                                    method=cv2.LMEDS)
                    if M is None or np.linalg.det(M[:, :2]) <= 0:
                        M = Mg
                    if M is not None:
                        target[v] = anchor_points[v] @ M[:, :2].T + M[:, 2]
            alpha[verts] = np.minimum(1.0, alpha[verts] + 0.1)
            P[t] = (1 - alpha[:, None]) * orig + alpha[:, None] * target
            bad = bad_triangles(tm, P[t])
            if not bad.any():
                break
        else:
            if Mg is not None and np.linalg.det(Mg[:, :2]) > 0:
                P[t] = anchor_points @ Mg[:, :2].T + Mg[:, 2]
        fixed[t] = float(np.linalg.norm(P[t] - orig, axis=1).max())
    return P, fixed


@dataclass
class _TriMesh:
    tris: np.ndarray


def _region(shape_hw, P, contour_ids, erode_px=4):
    H, W = shape_hw
    m = np.zeros((H, W), np.uint8)
    poly = P[contour_ids] if contour_ids is not None and len(contour_ids) >= 3 else cv2.convexHull(
        P.astype(np.float32))[:, 0, :]
    cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
    if erode_px > 0:
        er = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
        if er.sum() >= 50:
            m = er
    return m


def propagate_landmarks(frames: np.ndarray, mask_anchor: np.ndarray, anchor_pos: int, points: np.ndarray,
                        frame_ids: list[int] | None = None, max_features: int = 300, smoothing: float = 2.0,
                        fb_thresh: float = 1.0, min_features: int = 8, smooth_window: int = 7,
                        masks_ext: dict[int, np.ndarray] | None = None, contour_ids=None, cidx=None, frac=None,
                        tris: np.ndarray | None = None, exclude: np.ndarray | None = None,
                        repair_weights: np.ndarray | None = None) -> PointTracks:
    """frames: (T, H, W, 3) uint8 canvas-space window; ``points`` (L, 2) at frames[anchor_pos].

    Chained propagation outward from the anchor: at every step fresh features are detected
    inside the subject (polygon of the current contour landmarks), tracked to the next frame
    with forward-backward-checked LK, and the fitted affine + TPS step deformation moves all
    landmarks. Confidence of a frame = the weakest step on its path from the anchor."""
    T = len(frames)
    frame_ids = list(range(T)) if frame_ids is None else list(frame_ids)
    grays = [_gray(f) for f in frames]
    H, W = grays[0].shape
    L = len(points)
    P = np.zeros((T, L, 2))
    conf = np.zeros(T)
    method = [""] * T
    P[anchor_pos] = points
    conf[anchor_pos] = 1.0
    method[anchor_pos] = "anchor"
    dis = None
    fb_errs, n_feats = [], []
    size = float(np.sqrt(max((mask_anchor > 0.5).sum(), 1)))
    thr = max(2.0, 0.008 * size)
    for step in (-1, 1):
        k = anchor_pos + step
        while 0 <= k < T:
            g0, g1 = grays[k - step], grays[k]
            prev = P[k - step]
            if k - step == anchor_pos:
                reg = (mask_anchor > 0.5).astype(np.uint8)
                er = cv2.erode(reg, np.ones((9, 9), np.uint8))
                reg = er if er.sum() >= 50 else reg
            else:
                reg = _region((H, W), prev, contour_ids)
            if exclude is not None:   # screen-fixed overlays (subtitles) carry no subject motion
                reg = (reg > 0) & ~exclude
                reg = reg.astype(np.uint8)
            if dis is None:
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            src_pts, dst_pts = [], []
            f0 = cv2.goodFeaturesToTrack(g0, maxCorners=max_features, qualityLevel=0.01, minDistance=5, mask=reg,
                                         blockSize=7)
            if f0 is not None and len(f0):
                f0 = f0.astype(np.float32)
                f1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, f0, None, **LK)
                fb_, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, f1, None, **LK)
                fb = np.linalg.norm(fb_.reshape(-1, 2) - f0.reshape(-1, 2), axis=1)
                good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
                fb_errs.extend(fb[good].tolist())
                n_feats.append(int(good.sum()))
                src_pts.append(f0.reshape(-1, 2)[good].astype(float))
                dst_pts.append(f1.reshape(-1, 2)[good].astype(float))
            # dense flow samples (regularised by the same smooth model; never per-landmark flow,
            # which folds the mesh at occlusion edges)
            fl = dis.calc(g0, g1, None)
            bl = dis.calc(g1, g0, None)
            d0, d1 = _dense_samples(fl, bl, reg > 0, fb_thresh=fb_thresh)
            src_pts.append(d0)
            dst_pts.append(d1)
            s0, s1 = np.concatenate(src_pts), np.concatenate(dst_pts)
            step_conf = 0.0
            mapped = None
            if len(s0) >= min_features:
                mapped, support = _fit_deformation(s0, s1, prev, smoothing, thr=thr)
            if mapped is not None:
                P[k] = mapped
                n_dense = len(d0)
                step_conf = support * min(1.0, len(s0) / 60.0)
                method[k] = "features+flow" if n_dense < len(s0) else "flow"
            else:
                P[k] = prev
                method[k] = "hold"
            conf[k] = min(conf[k - step], step_conf)
            k += step
    raw = P.copy()
    if masks_ext:
        P = _snap_to_masks(P, frame_ids, masks_ext, contour_ids, cidx, frac, anchor_pos)
    if T >= 5 and smooth_window >= 5:
        w = min(smooth_window, T if T % 2 else T - 1)
        if w >= 5:
            S = savgol_filter(P, w, 2, axis=0, mode="interp")
            e = S[anchor_pos] - points
            kk = np.arange(T) - anchor_pos
            S = S - np.exp(-(kk / 3.0) ** 2)[:, None, None] * e[None]
            S[anchor_pos] = points
            P = S
    repaired = {}
    if tris is not None and len(tris):
        P, repaired = repair_folds(P, points, np.asarray(tris), anchor_pos, weights=repair_weights)
    jitter = float(np.linalg.norm(np.diff(P, 2, axis=0), axis=2).mean()) if T >= 3 else 0.0
    stats = {"mean_features_per_step": float(np.mean(n_feats)) if n_feats else 0.0,
             "min_confidence": float(conf.min()), "mean_confidence": float(conf.mean()),
             "methods": {m: method.count(m) for m in set(method)},
             "median_fb_error": float(np.median(fb_errs)) if fb_errs else None,
             "smoothing_shift_px": float(np.abs(P - raw).max()), "accel_px": jitter,
             "fold_repaired_frames": {int(frame_ids[t]): round(v, 2) for t, v in repaired.items()}}
    return PointTracks(frames=frame_ids, points=P, confidence=conf, method=method, anchor_pos=anchor_pos, stats=stats)


def _snap_to_masks(P, frame_ids, masks_ext, contour_ids, cidx, frac, anchor_pos, max_snap=12.0):
    """Move contour landmarks to the nearest boundary of an external mask (bounded), and
    carry ring/outer landmarks by the displacement of their contour point."""
    from scipy.ndimage import distance_transform_edt

    if contour_ids is None or not len(contour_ids):
        return P
    P = P.copy()
    for t, fi in enumerate(frame_ids):
        if t == anchor_pos or fi not in masks_ext:
            continue
        m = masks_ext[fi] > 0.5
        edge = m ^ cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if not edge.any():
            continue
        _, (iy, ix) = distance_transform_edt(~edge, return_indices=True)
        H, W = m.shape
        c = P[t, contour_ids]
        xi = np.clip(np.rint(c[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.rint(c[:, 1]).astype(int), 0, H - 1)
        tgt = np.stack([ix[yi, xi], iy[yi, xi]], 1).astype(float)
        d = tgt - c
        nrm = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.where(nrm > max_snap, d * max_snap / np.maximum(nrm, 1e-9), d)
        disp = np.zeros((len(contour_ids), 2))
        disp[:] = d
        # smooth displacement along the contour (keeps order, avoids crossings)
        k = 2
        disp = np.stack([np.convolve(np.concatenate([disp[-k:, j], disp[:, j], disp[:k, j]]),
                                     np.ones(2 * k + 1) / (2 * k + 1), "valid") for j in range(2)], 1)
        by_c = {int(cidx[i]): disp[n] for n, i in enumerate(contour_ids)}
        for i in range(P.shape[1]):
            ci = int(cidx[i])
            if ci in by_c:
                w = min(float(frac[i]), 1.0) if frac is not None else 1.0
                P[t, i] += w * by_c[ci]
    return P
