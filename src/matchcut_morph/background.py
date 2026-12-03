"""Clean-background reconstruction and the three background transitions.

Clean plates: the subject (dilated) is removed from each overlap frame and filled
from *other frames of the same clip* where that region was visible, after aligning
them with a robust background homography (features outside the subject, RANSAC;
identity for locked-off shots). The nearest-in-time valid sample wins (sharp and
temporally stable). Residual pixels never seen in any frame are inpainted ONCE on the
anchor plate (OpenCV Telea) and that fill is carried to the other frames with the
same homographies (no independent per-frame inpainting flicker). The residual mask
is kept so the renderer can measure how much hallucinated plate is actually visible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .easing import smoothstep


@dataclass
class Plates:
    plates: dict[int, np.ndarray]          # frame index -> clean RGB uint8 (canvas)
    residual: dict[int, np.ndarray]        # frame index -> float mask of inpainted pixels
    removal: dict[int, np.ndarray]         # frame index -> removed (dilated subject) mask
    stats: dict = field(default_factory=dict)


def _bg_homographies(grays, masks, max_corners=600):
    """H[t] maps frame t -> frame t+1 (background motion), identity on failure."""
    Hs, ok = [], []
    for t in range(len(grays) - 1):
        bg = (cv2.dilate((masks[t] > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0).astype(np.uint8)
        p = cv2.goodFeaturesToTrack(grays[t], maxCorners=max_corners, qualityLevel=0.01, minDistance=8, mask=bg)
        H = np.eye(3)
        good = False
        if p is not None and len(p) >= 15:
            q, st, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 1], p, None, winSize=(21, 21), maxLevel=3)
            st = st.ravel() == 1
            if st.sum() >= 15:
                H_, inl = cv2.findHomography(p[st], q[st], cv2.RANSAC, 2.0)
                if H_ is not None and inl.sum() >= 12:
                    H, good = H_, True
        Hs.append(H)
        ok.append(good)
    return Hs, ok


def _chain(Hs, i, j):
    """Homography mapping frame i -> frame j."""
    M = np.eye(3)
    if j > i:
        for t in range(i, j):
            M = Hs[t] @ M
    else:
        for t in range(i - 1, j - 1, -1):
            M = np.linalg.inv(Hs[t]) @ M
    return M


def build_clean_backgrounds(frames: np.ndarray, masks: np.ndarray, targets: list[int], anchor: int,
                            dilate_px: int = 6, hole_margin_px: int = 2, inpaint_radius: int = 5,
                            max_sources: int | None = None) -> Plates:
    """frames/masks: window arrays (T, H, W[, 3]); ``targets``: window positions that need a plate;
    ``anchor``: window position of the reference plate (inpainted once).

    In the *target* frame only the subject support (+ ``hole_margin_px``) is replaced, so
    real background visible right next to the subject is kept. A *source* frame lends a
    pixel only if it is outside that frame's subject dilated by ``dilate_px`` (safety
    margin against mask/edge residue)."""
    T, H, W = frames.shape[:3]
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    Hs, hok = _bg_homographies(grays, masks)
    k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
    kh = np.ones((2 * hole_margin_px + 1, 2 * hole_margin_px + 1), np.uint8)
    removal = [cv2.dilate((m > 0.02).astype(np.uint8), k) for m in masks]
    holes = [cv2.dilate((m > 0.02).astype(np.uint8), kh) for m in masks]
    plates, residual, rem = {}, {}, {}
    order = [anchor] + [t for t in targets if t != anchor]
    ref_plate = None
    n_src = []
    for t in order:
        hole = holes[t].astype(bool)
        plate = frames[t].copy()
        need = hole.copy()
        cands = sorted([j for j in range(T) if j != t], key=lambda j: (abs(j - t), j))
        if max_sources:
            cands = cands[:max_sources]
        used = 0
        for j in cands:
            if not need.any():
                break
            M = _chain(Hs, j, t)
            wf = cv2.warpPerspective(frames[j], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            vis = cv2.warpPerspective((1 - removal[j]).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            vis = cv2.erode(vis, np.ones((3, 3), np.uint8)).astype(bool)
            take = need & vis
            if take.any():
                plate[take] = wf[take]
                need &= ~take
                used += 1
        n_src.append(used)
        res = need.copy()
        if res.any():
            if t == anchor or ref_plate is None:
                plate = cv2.inpaint(plate, res.astype(np.uint8), inpaint_radius, cv2.INPAINT_TELEA)
                ref_plate = plate.copy()
            else:
                M = _chain(Hs, anchor, t)
                wr = cv2.warpPerspective(ref_plate, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                plate[res] = wr[res]
        elif t == anchor:
            ref_plate = plate.copy()
        # soften the seam between original and filled pixels (~1 px) at the hole border
        if hole.any():
            soft = np.maximum(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.8), (masks[t] > 0.02))
            plate = np.rint(soft[..., None] * plate + (1 - soft[..., None]) * frames[t]).astype(np.uint8)
        plates[t] = plate
        residual[t] = cv2.GaussianBlur(res.astype(np.float32), (0, 0), 1.0)
        rem[t] = hole.astype(np.float32)
    stats = {"homography_ok_fraction": float(np.mean(hok)) if hok else 1.0,
             "residual_fraction_of_removal": {int(t): float(residual[t].sum() / max(rem[t].sum(), 1)) for t in plates},
             "mean_sources_used": float(np.mean(n_src)) if n_src else 0.0}
    return Plates(plates, residual, rem, stats)


# ---------------------------------------------------------------- background transitions
def reveal_field(seed: np.ndarray) -> np.ndarray:
    """Signed distance (px) to a binary seed silhouette: negative inside."""
    s = (seed > 0.5).astype(np.uint8)
    if not s.any():
        raise ValueError("empty reveal seed")
    dout = cv2.distanceTransform(1 - s, cv2.DIST_L2, 5)
    din = cv2.distanceTransform(s, cv2.DIST_L2, 5)
    return (dout - din).astype(np.float32)


def reveal_radius_range(d: np.ndarray, edge: float) -> tuple[float, float]:
    """Radius endpoints such that R == 0 everywhere at u=0 and R == 1 everywhere at u=1."""
    return float(d.min() - edge / 2 - 1.0), float(d.max() + edge / 2 + 1.0)


def reveal_alpha(d: np.ndarray, radius: float, edge: float) -> np.ndarray:
    return smoothstep((radius - d + edge / 2) / edge).astype(np.float32)


def snap_weights(u: np.ndarray, snap_fraction: float, soften: int) -> np.ndarray:
    """Background weight per frame for the snap mode. The (optional) soften ramp is kept
    strictly inside the transition so it is never swallowed by the endpoint frames."""
    u = np.asarray(u)
    n = len(u)
    k = np.arange(n)
    k_snap = int(np.argmax(u >= snap_fraction)) if (u >= snap_fraction).any() else n - 1
    soften = int(max(0, min(soften, n - 3)))
    k_snap = int(np.clip(k_snap, 1, max(1, n - 2 - soften)))
    if soften <= 0:
        return (k >= k_snap).astype(float)
    return np.clip((k - k_snap + 1) / (soften + 1), 0, 1)
