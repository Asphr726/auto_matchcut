"""Expanding portal: from the phone screen out to B's full picture rectangle.

The front advances in *pixels* from the screen quad (distance field, so it starts as
the screen's shape), with a wide soft edge and low-frequency noise so it reads as the
two worlds dissolving into each other rather than a growing rectangle. B's picture
rectangle is a hard boundary of B's content, so alpha also falls off softly toward
it; that falloff closes as the letterbox bars arrive, when the rectangle boundary
*is* the frame/bar edge.
"""
from __future__ import annotations

import cv2
import numpy as np

from .screen import polygon_sdf


def noise_field(hw, scale_px: float, seed: int) -> np.ndarray:
    """Smooth noise in [-1, 1] (bicubic upsampled lattice)."""
    H, W = hw
    rng = np.random.default_rng(seed)
    gh, gw = max(2, int(H / scale_px) + 3), max(2, int(W / scale_px) + 3)
    g = rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
    n = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    return n / max(float(np.abs(n).max()), 1e-6)


def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def fields(quad_out: np.ndarray, rect_out: np.ndarray, hw):
    """(d_quad >= 0 outside the screen, d_rect >= 0 inside B's rect, inside-rect AA alpha)."""
    H, W = hw
    xs, ys = np.arange(W), np.arange(H)
    dq = np.maximum(polygon_sdf(quad_out, xs, ys), 0).astype(np.float32)
    sr = polygon_sdf(rect_out, xs, ys)
    dr = np.maximum(-sr, 0).astype(np.float32)
    inside = np.clip(0.5 - sr, 0, 1).astype(np.float32)
    return dq, dr, inside


def portal_alpha(dq, dr, inside, p: float, feather_px: float, falloff_px: float, noise: np.ndarray,
                 noise_amp_px: float) -> np.ndarray:
    """Portal opacity for progress ``p`` in [0,1]. p=0: closed (only the screen, drawn
    separately); p=1: every pixel of B's rectangle fully open."""
    p = float(np.clip(p, 0, 1))
    if p <= 0:
        return np.zeros_like(dq)
    amp = noise_amp_px * np.sin(np.pi * p)
    d = dq + amp * noise
    dmax = float(dq[inside > 0.5].max()) if (inside > 0.5).any() else float(dq.max())
    reach = p * (dmax + feather_px + noise_amp_px)
    a = _ss((reach - d) / max(feather_px, 1e-3))
    if falloff_px > 1e-3:
        a = a * _ss(dr / falloff_px)
    if p >= 1.0:
        a = np.ones_like(a)
    return a.astype(np.float32)
