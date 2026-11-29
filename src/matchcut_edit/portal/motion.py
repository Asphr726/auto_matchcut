"""Within-clip background motion.

``S[i]`` (r1) maps r1 frame-0 coordinates to r1 frame-i coordinates: the m2 layer is
attached to r1's *background* (not to the phone), so the phone reads as a window.
``G[j]`` (m2) maps m2 frame-j coordinates to the m2 reference frame (stabilisation).

Rotation/scale come from LK-tracked features (similarity, RANSAC) chained frame to
frame; translation is re-anchored with sub-pixel ECC on a landmark ROI (the spire /
tower), which is what the eye judges at the seam.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)


def _poly_mask(hw, polys, val=255):
    m = np.zeros(hw, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float64)).astype(np.int32)], val)
    return m


def chain_similarity(grays: list[np.ndarray], excl: list[np.ndarray], max_corners: int = 800,
                     thresh: float = 1.0) -> tuple[np.ndarray, list[int]]:
    """T[i]: frame0 -> frame i (3x3), chained from frame-to-frame similarities."""
    T = [np.eye(3)]
    n_inl = [0]
    for i in range(1, len(grays)):
        p = cv2.goodFeaturesToTrack(grays[i - 1], max_corners, 0.005, 8, mask=255 - excl[i - 1])
        M, k = None, 0
        if p is not None and len(p) >= 8:
            p2, st, _ = cv2.calcOpticalFlowPyrLK(grays[i - 1], grays[i], p, None, winSize=(21, 21), maxLevel=3)
            # forward-backward check
            p1b, st2, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[i - 1], p2, None, winSize=(21, 21), maxLevel=3)
            fb = np.linalg.norm((p1b - p).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
            if ok.sum() >= 8:
                M, inl = cv2.estimateAffinePartial2D(p[ok], p2[ok], method=cv2.RANSAC, ransacReprojThreshold=thresh)
                k = int(inl.sum()) if inl is not None else 0
        step = np.eye(3) if M is None else np.vstack([M, [0, 0, 1]])
        T.append(step @ T[-1])
        n_inl.append(k)
    return np.array(T), n_inl


def ecc_translation(tmpl: np.ndarray, img: np.ndarray, xy0, init_xy, tmask=None, iters: int = 200) -> tuple[np.ndarray, float]:
    """Sub-pixel location (top-left) of ``tmpl`` in ``img`` near ``init_xy``."""
    warp = np.array([[1, 0, init_xy[0]], [0, 1, init_xy[1]]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(tmpl.astype(np.float32), img.astype(np.float32), warp,
                                        cv2.MOTION_TRANSLATION, crit, None, 3)
    except cv2.error:
        return np.asarray(init_xy, np.float64), 0.0
    return warp[:, 2].astype(np.float64), float(cc)


def ecc_similarity_roi(tmpl, img, init: np.ndarray, tmask=None, iters: int = 300) -> tuple[np.ndarray, float]:
    """ECC with MOTION_EUCLIDEAN would not allow scale; use AFFINE then project to a
    similarity. ``init`` (2x3) maps template coords -> img coords."""
    warp = init.astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(tmpl.astype(np.float32), img.astype(np.float32), warp,
                                        cv2.MOTION_AFFINE, crit, None, 3)
    except cv2.error:
        return init.astype(np.float64), 0.0
    A = warp[:, :2].astype(np.float64)
    a = 0.5 * (A[0, 0] + A[1, 1])
    b = 0.5 * (A[1, 0] - A[0, 1])
    out = np.array([[a, -b, warp[0, 2]], [b, a, warp[1, 2]]], np.float64)
    return out, float(cc)


def r1_background_motion(frames: np.ndarray, quads: np.ndarray, arm_poly, spire_roi, spire_mask_polys=(),
                         quad_dilate: int = 40) -> tuple[np.ndarray, dict]:
    """S (N,3,3): r1 frame0 coords -> frame i coords."""
    H, W = frames.shape[1:3]
    grays = [_gray(f) for f in frames]
    excl = []
    for q in quads:
        m = _poly_mask((H, W), [q])
        m = cv2.dilate(m, np.ones((2 * quad_dilate + 1, 2 * quad_dilate + 1), np.uint8))
        m |= _poly_mask((H, W), [arm_poly])
        excl.append(m)
    T, n_inl = chain_similarity(grays, excl)
    # re-anchor translation on the spire
    x0, y0, x1, y1 = spire_roi
    tmpl = grays[0][y0:y1, x0:x1]
    tmask = np.full(tmpl.shape, 255, np.uint8)
    for p in spire_mask_polys:  # e.g. thumb region inside the ROI
        cv2.fillPoly(tmask, [np.round(np.asarray(p) - [x0, y0]).astype(np.int32)], 0)
    c = np.array([(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0, 1.0])
    S, ccs, corr = [], [], []
    for i, Ti in enumerate(T):
        pred = (Ti @ c)[:2]
        init = pred - [(x1 - x0 - 1) / 2.0, (y1 - y0 - 1) / 2.0]
        tl, cc = ecc_translation(tmpl, grays[i], (x0, y0), init, tmask)
        meas = tl + [(x1 - x0 - 1) / 2.0, (y1 - y0 - 1) / 2.0]
        d = meas - pred if cc > 0.6 else np.zeros(2)
        Tc = np.eye(3)
        Tc[:2, 2] = d
        S.append(Tc @ Ti)
        ccs.append(cc)
        corr.append(d.tolist())
    S = np.array(S)
    # light temporal smoothing of the correction-free residual jitter: [1,2,1]
    if len(S) >= 3:
        S2 = S.copy()
        S2[1:-1] = 0.25 * S[:-2] + 0.5 * S[1:-1] + 0.25 * S[2:]
        S = S2
    return S, {"inliers": n_inl, "spire_ecc": ccs, "spire_correction_px": corr}


def m2_stabilization(frames: np.ndarray, ref: int, tower_roi, include_polys=(), exclude_polys=(),
                     min_cc: float = 0.85, smooth_sigma: float = 3.0) -> tuple[np.ndarray, dict]:
    """G (N,3,3): m2 frame j coords -> m2 frame ``ref`` coords.

    Primary: ECC similarity of the tower ROI (spire + belfry, which stays above the
    actors' heads) tracked *sequentially* outward from ``ref`` (each frame initialised
    from its neighbour, so the slow dolly-out scale change never exceeds ECC's basin).
    Fallback for frames where ECC fails: the neighbour's estimate composed with a
    feature-tracked step restricted to ``include_polys`` minus ``exclude_polys``."""
    H, W = frames.shape[1:3]
    grays = [_gray(f) for f in frames]
    N = len(grays)
    inc = _poly_mask((H, W), include_polys) if include_polys else np.full((H, W), 255, np.uint8)
    if exclude_polys:
        inc &= 255 - _poly_mask((H, W), exclude_polys)
    T, n_inl = chain_similarity(grays, [255 - inc] * N)  # frame0 -> frame j (fallback)
    x0, y0, x1, y1 = tower_roi
    tmpl = grays[ref][y0:y1, x0:x1]
    Tt = np.eye(3)
    Tt[:2, 2] = [x0, y0]
    Mt = [None] * N  # template coords -> frame j coords (3x3)
    ccs = [0.0] * N
    Mt[ref], ccs[ref] = Tt.copy(), 1.0
    for order in (range(ref + 1, N), range(ref - 1, -1, -1)):
        for j in order:
            nb = j - 1 if j > ref else j + 1
            step = T[j] @ np.linalg.inv(T[nb])  # feature step nb -> j
            init = (step @ Mt[nb])[:2]
            M, cc = ecc_similarity_roi(tmpl, grays[j], init)
            ccs[j] = cc
            Mt[j] = np.vstack([M, [0, 0, 1]]) if cc >= min_cc else step @ Mt[nb]
    c = np.array([(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0])
    R = np.array([m @ np.linalg.inv(Tt) for m in Mt])  # ref coords -> frame j coords
    R = smooth_similarities(R, c, smooth_sigma, ref)
    G = np.array([np.linalg.inv(r) for r in R])
    return G, {"inliers": n_inl, "tower_ecc": ccs}


def smooth_similarities(Ms: np.ndarray, pivot, sigma: float, keep: int | None = None) -> np.ndarray:
    """Gaussian-smooth a sequence of 3x3 similarities in (log s, theta, image of
    ``pivot``) space -- decoupled from the origin, unlike smoothing raw tx/ty."""
    if sigma <= 0 or len(Ms) < 3:
        return Ms
    from scipy.ndimage import gaussian_filter1d

    pivot = np.asarray(pivot, np.float64)
    ls = np.log(np.hypot(Ms[:, 0, 0], Ms[:, 1, 0]))
    th = np.unwrap(np.arctan2(Ms[:, 1, 0], Ms[:, 0, 0]))
    p = np.einsum("nij,j->ni", Ms[:, :2, :2], pivot) + Ms[:, :2, 2]
    ls, th = gaussian_filter1d(ls, sigma, mode="nearest"), gaussian_filter1d(th, sigma, mode="nearest")
    p = gaussian_filter1d(p, sigma, axis=0, mode="nearest")
    out = np.zeros_like(Ms)
    for k in range(len(Ms)):
        s = np.exp(ls[k])
        A = s * np.array([[np.cos(th[k]), -np.sin(th[k])], [np.sin(th[k]), np.cos(th[k])]])
        out[k, :2, :2] = A
        out[k, :2, 2] = p[k] - A @ pivot
        out[k, 2, 2] = 1.0
    if keep is not None:  # re-pin the reference frame exactly
        fix = Ms[keep] @ np.linalg.inv(out[keep])
        out = np.array([fix @ o for o in out])
    return out
