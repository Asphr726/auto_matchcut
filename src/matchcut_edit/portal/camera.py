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


def screen_lock(quad: np.ndarray, out_wh, margin: float = 0.04) -> np.ndarray:
    """Similarity A -> output that levels the phone and makes its screen fill the
    frame: screen centre -> output centre, screen width (and height) >= (1+margin) x
    the frame, so the bezel and rounded corners sit just outside the picture."""
    W, H = out_wh
    q = np.asarray(quad, np.float64)
    top, bot = q[1] - q[0], q[2] - q[3]
    left, right = q[3] - q[0], q[2] - q[1]
    d = top / np.linalg.norm(top) + bot / np.linalg.norm(bot)
    th = math.atan2(d[1], d[0])
    width = 0.5 * (np.linalg.norm(top) + np.linalg.norm(bot))
    height = 0.5 * (np.linalg.norm(left) + np.linalg.norm(right))
    s = max(W * (1 + margin) / width, H * (1 + margin) / height)
    c = q.mean(0)
    R = np.array([[math.cos(-th), -math.sin(-th)], [math.sin(-th), math.cos(-th)]])
    Z = np.eye(3)
    Z[:2, :2] = s * R
    Z[:2, 2] = np.array([(W - 1) / 2.0, (H - 1) / 2.0]) - s * R @ c
    return Z


def screen_push_transforms(S_tau, H0, G_j, w, F, z, f, quad, out_wh, b_center, margin: float = 0.04):
    """The camera pushes into the phone; B never leaves the screen.

    A      = S . H0 . G^w          B -> A frame (window alignment)
    Z_end  = screen_lock(quad)     A -> output with the screen filling the frame
    B_end  = Z_end^-1 . F          B placed *on the screen* so that at the end it is F
    B_A(t) = interp(A, B_end, f)   B on the phone: transparent window -> playing the film
    Z(t)   = interp(I, Z_end, z)   virtual camera (screen centre travels straight)
    M(t)   = Z . B_A               B -> output;  z = f = 1  =>  M = F exactly
    """
    Gw = power_similarity(G_j, w, b_center)
    A = S_tau @ H0 @ Gw
    Z_end = screen_lock(quad, out_wh, margin)
    B_end = np.linalg.inv(Z_end) @ F
    B_A = to3(interpolate_about(A[:2], B_end[:2], f, b_center))
    c = np.asarray(quad, np.float64).mean(0)
    Z = to3(interpolate_about(np.eye(3)[:2], Z_end[:2], z, c))
    return A, Z @ B_A, Z


def dolly_transforms(S_tau, H0, G_j, w, F, z, quad, out_wh, b_center, margin: float = 0.04):
    """A dolly toward the phone: near things (hand, phone) grow much faster than the
    far background, and B stays locked to the background the whole way.

    A      = S . H0 . G^w                 B -> A frame
    Z_bg   = interp(I, F . A^-1, z)       A background -> output (ends with B == F)
    Z_fg   = interp(I, screen_lock, z)    A foreground (hand+phone) -> output (screen fills frame)
    M      = Z_bg . A                     B -> output: window-aligned for every z, F at z = 1
    Both cameras pivot on the screen centre, so the phone stage (z = 0) is untouched.
    """
    Gw = power_similarity(G_j, w, b_center)
    A = S_tau @ H0 @ Gw
    c = np.asarray(quad, np.float64).mean(0)
    Z_bg = to3(interpolate_about(np.eye(3)[:2], (F @ np.linalg.inv(A))[:2], z, c))
    Z_fg = to3(interpolate_about(np.eye(3)[:2], screen_lock(quad, out_wh, margin)[:2], z, c))
    return A, Z_bg @ A, Z_bg, Z_fg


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
