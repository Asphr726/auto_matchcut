"""Per-frame layer transforms (all 3x3, all similarities).

A(t) = S[tau] . H0 . G[j]^w      B frame j  -> A frame tau  (B rides on A's background)
F                                 B frame    -> output: final letterboxed full frame
Z(t) = interp_about(I, F.A^-1, z(u), pivot = screen centre)   A frame -> output
M(t) = Z(t) . A(t)                B frame j  -> output
At u = 1, z = 1, so M = F exactly and the last push frame equals the first tail frame.
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import contain_fit, interpolate_about, to3


def letterbox_F(b_active_xyxy, out_wh) -> np.ndarray:
    """B full-frame coords -> output, mapping B's active picture to a centred,
    width-filling letterbox (pixel-centre convention of geometry._fit)."""
    x0, y0, x1, y1 = b_active_xyxy
    F = to3(contain_fit((x1 - x0, y1 - y0), out_wh))
    T = np.eye(3)
    T[:2, 2] = [-x0, -y0]
    return F @ T


def power_similarity(G: np.ndarray, w: float, pivot) -> np.ndarray:
    """G^w for a similarity: log-scale/angle interpolate linearly and the image of
    ``pivot`` moves on a straight line."""
    if w >= 1.0:
        return G.copy()
    if w <= 0.0:
        return np.eye(3)
    return to3(interpolate_about(np.eye(3)[:2], G[:2], w, pivot))


def layer_transforms(S_tau, H0, G_j, w, F, z, pivot_a, b_pivot, overzoom: float = 1.0):
    """Return (A, M, Z_a): B->A, B->output, A->output."""
    Gw = power_similarity(G_j, w, b_pivot)
    A = S_tau @ H0 @ Gw
    target = F @ np.linalg.inv(A)
    Z = to3(interpolate_about(np.eye(3)[:2], target[:2], z, pivot_a))
    M = Z @ A
    Z_a = Z
    if overzoom != 1.0 and z > 0:  # extra push on the A layer only (breaks the seam on purpose)
        c = Z @ np.array([pivot_a[0], pivot_a[1], 1.0])
        k = math.exp(math.log(overzoom) * z)
        Zo = np.array([[k, 0, c[0] * (1 - k)], [0, k, c[1] * (1 - k)], [0, 0, 1.0]])
        Z_a = Zo @ Z
    return A, M, Z_a
