"""2D similarity-transform helpers.

Conventions
-----------
* A transform is a 2x3 float64 matrix ``M`` mapping *source* pixel coords (x, y, 1)
  to *destination* pixel coords, i.e. the matrix you would pass to ``cv2.warpAffine``.
* A similarity is parameterised as ``(log_s, theta, tx, ty)``: ``x' = s R(theta) x + t``.
  Interpolation happens in this space (log-scale, angle, translation), never by
  lerping raw matrix coefficients (spec §Stage 4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def to3(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        return M.copy()
    out = np.eye(3)
    out[:2] = M
    return out


def to2(M: np.ndarray) -> np.ndarray:
    return np.asarray(M, dtype=np.float64)[:2].copy()


def compose(*Ms: np.ndarray) -> np.ndarray:
    """compose(A, B, C) = A @ B @ C (apply C first)."""
    out = np.eye(3)
    for M in Ms:
        out = out @ to3(M)
    return out[:2]


def invert(M: np.ndarray) -> np.ndarray:
    return np.linalg.inv(to3(M))[:2]


def identity() -> np.ndarray:
    return np.eye(3)[:2].copy()


def similarity(log_s: float = 0.0, theta: float = 0.0, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    s = math.exp(log_s)
    c, si = math.cos(theta), math.sin(theta)
    return np.array([[s * c, -s * si, tx], [s * si, s * c, ty]], dtype=np.float64)


def similarity_about(center_xy, log_s: float = 0.0, theta: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Scale/rotate about ``center_xy`` then translate by (dx, dy)."""
    cx, cy = center_xy
    S = similarity(log_s, theta)
    T1 = similarity(0, 0, -cx, -cy)
    T2 = similarity(0, 0, cx + dx, cy + dy)
    return compose(T2, S, T1)


def decompose(M: np.ndarray) -> tuple[float, float, float, float]:
    """Return (log_s, theta, tx, ty) of a similarity (best fit if slightly non-similar)."""
    M = to2(M)
    a, b = M[0, 0], M[1, 0]
    s = math.hypot(a, b)
    theta = math.atan2(b, a)
    return math.log(max(s, 1e-12)), theta, float(M[0, 2]), float(M[1, 2])


def is_similarity(M: np.ndarray, tol: float = 1e-6) -> bool:
    M = to2(M)
    return abs(M[0, 0] - M[1, 1]) < tol and abs(M[0, 1] + M[1, 0]) < tol


def apply(M: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts @ to2(M)[:, :2].T + to2(M)[:, 2]


def _fit(src_wh, dst_wh, s: float) -> np.ndarray:
    """Similarity with scale ``s`` that centres src on dst, in the *pixel-centre*
    convention (pixel k covers [k-0.5, k+0.5]): the continuous src domain
    [-0.5, sw-0.5] maps to a box centred on dst's [-0.5, dw-0.5]. This makes the
    mapping resolution-independent (an analysis copy and the native frame cover the
    same canvas area)."""
    sw, sh = src_wh
    dw, dh = dst_wh
    tx = (dw - s * sw) / 2.0 + 0.5 * s - 0.5
    ty = (dh - s * sh) / 2.0 + 0.5 * s - 0.5
    return similarity(math.log(s), 0.0, tx, ty)


def cover_fit(src_wh, dst_wh) -> np.ndarray:
    """Scale-to-cover + centre (no distortion): every dst pixel is covered by src."""
    sw, sh = src_wh
    dw, dh = dst_wh
    return _fit(src_wh, dst_wh, max(dw / sw, dh / sh))


def contain_fit(src_wh, dst_wh) -> np.ndarray:
    """Scale-to-fit + centre (letterbox)."""
    sw, sh = src_wh
    dw, dh = dst_wh
    return _fit(src_wh, dst_wh, min(dw / sw, dh / sh))


def scale_transform(M: np.ndarray, src_scale: float, dst_scale: float) -> np.ndarray:
    """Re-express M (src->dst) for images resized by src_scale / dst_scale."""
    return compose(similarity(math.log(dst_scale)), M, similarity(-math.log(src_scale)))


def _src_inside(Q: np.ndarray, src_wh, tol: float) -> np.ndarray:
    sw, sh = src_wh
    return ((Q[..., 0] >= -0.5 - tol) & (Q[..., 0] <= sw - 0.5 + tol)
            & (Q[..., 1] >= -0.5 - tol) & (Q[..., 1] <= sh - 0.5 + tol))


def uncovered_fraction(M_src_to_dst: np.ndarray, src_wh, dst_wh, grid: int = 48) -> float:
    """Fraction of destination pixel centres whose pre-image falls outside the source
    pixel domain [-0.5, w-0.5] x [-0.5, h-0.5] (sampled on a grid x grid lattice)."""
    dw, dh = dst_wh
    xs = np.linspace(0, dw - 1, grid)
    ys = np.linspace(0, dh - 1, grid)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    Q = apply(invert(M_src_to_dst), P)
    return float((~_src_inside(Q, src_wh, 1e-6)).mean())


def corners_covered(M_src_to_dst: np.ndarray, src_wh, dst_wh, tol_px: float = 1e-6) -> bool:
    """True iff every destination pixel centre maps inside the source pixel domain
    (checking the 4 corner pixel centres suffices: the warped source is convex).
    ``tol_px`` is in source pixels."""
    dw, dh = dst_wh
    C = np.array([[0, 0], [dw - 1, 0], [0, dh - 1], [dw - 1, dh - 1]], dtype=np.float64)
    Q = apply(invert(M_src_to_dst), C)
    return bool(_src_inside(Q, src_wh, tol_px).all())


def min_cover_zoom(M_src_to_dst: np.ndarray, src_wh, dst_wh, center_xy=None, max_zoom: float = 4.0) -> float:
    """Smallest extra zoom z >= 1 (about ``center_xy`` in dst) so that the zoomed
    transform covers the whole destination. Returns ``inf`` if impossible within max_zoom."""
    dw, dh = dst_wh
    if center_xy is None:
        center_xy = ((dw - 1) / 2.0, (dh - 1) / 2.0)
    if corners_covered(M_src_to_dst, src_wh, dst_wh):
        return 1.0
    lo, hi = 1.0, max_zoom
    if not corners_covered(compose(similarity_about(center_xy, math.log(hi)), M_src_to_dst), src_wh, dst_wh):
        return float("inf")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if corners_covered(compose(similarity_about(center_xy, math.log(mid)), M_src_to_dst), src_wh, dst_wh):
            hi = mid
        else:
            lo = mid
    return hi


@dataclass
class SimParams:
    log_s: float = 0.0
    theta: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def matrix(self) -> np.ndarray:
        return similarity(self.log_s, self.theta, self.tx, self.ty)

    @staticmethod
    def of(M: np.ndarray) -> "SimParams":
        return SimParams(*decompose(M))


def interpolate_similarity(M0: np.ndarray, M1: np.ndarray, w: float) -> np.ndarray:
    """Interpolate between two similarities in (log s, theta, t) space.

    w=0 -> M0, w=1 -> M1. The translation is interpolated for the *fixed point
    behaviour* of the canvas center, which avoids the swinging arc you get when
    lerping tx/ty of a rotating/scaling matrix directly.
    """
    p0, p1 = SimParams.of(M0), SimParams.of(M1)
    dth = (p1.theta - p0.theta + math.pi) % (2 * math.pi) - math.pi
    log_s = (1 - w) * p0.log_s + w * p1.log_s
    theta = p0.theta + w * dth
    tx = (1 - w) * p0.tx + w * p1.tx
    ty = (1 - w) * p0.ty + w * p1.ty
    return similarity(log_s, theta, tx, ty)


def interpolate_about(M0: np.ndarray, M1: np.ndarray, w: float, pivot_src_xy) -> np.ndarray:
    """Interpolate two similarities so that the image of ``pivot_src_xy`` moves on a
    straight line while log-scale and angle interpolate linearly."""
    p0, p1 = SimParams.of(M0), SimParams.of(M1)
    dth = (p1.theta - p0.theta + math.pi) % (2 * math.pi) - math.pi
    log_s = (1 - w) * p0.log_s + w * p1.log_s
    theta = p0.theta + w * dth
    q0 = apply(M0, [pivot_src_xy])[0]
    q1 = apply(M1, [pivot_src_xy])[0]
    q = (1 - w) * q0 + w * q1
    S = similarity(log_s, theta)
    t = q - apply(S, [pivot_src_xy])[0]
    return similarity(log_s, theta, t[0], t[1])


def smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def smootherstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)
