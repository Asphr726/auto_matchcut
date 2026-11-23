"""Anchor-Lock & Release camera path (spec Stage 4).

B starts at the cut with the alignment R* (anchor locked onto A's composition),
holds it for ``hold`` frames, then eases back to its native framing (identity) over
``release`` frames. Interpolation is done in (log s, theta, translation-of-pivot)
space so the anchor moves on a straight line and scale changes geometrically; the
result is a valid similarity at every frame (no lerp of raw matrix coefficients).

A per-frame *coverage clamp* adds the minimal extra zoom about the pivot so that no
uncovered (black) border can appear; the zoom sequence is smoothed so the clamp
itself cannot introduce jitter (AutoFlip / Grundmann-style "smooth path" idea,
heavily simplified).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import geometry as G

EASINGS = {
    "smoothstep": G.smoothstep,
    "smootherstep": G.smootherstep,
    "linear": lambda u: min(max(u, 0.0), 1.0),
}


def release_weights(n: int, hold: int, release: int, easing: str = "smootherstep") -> np.ndarray:
    """w[k] = weight of the *native* framing for B frame k (0 = fully aligned)."""
    e = EASINGS[easing]
    w = np.zeros(n)
    for k in range(n):
        if k < hold:
            w[k] = 0.0
        elif release <= 0:
            w[k] = 1.0
        else:
            w[k] = e((k - hold + 1) / release) if k - hold + 1 < release else 1.0
    return w


def release_path(R: np.ndarray, n: int, hold: int, release: int, b_to_canvas: np.ndarray, b_wh,
                 canvas_wh, pivot_canvas=None, easing: str = "smootherstep") -> tuple[list[np.ndarray], dict]:
    """Return per-frame R_k (canvas->canvas) for k = 0..n-1 and a trajectory log."""
    W, H = canvas_wh
    if pivot_canvas is None:
        pivot_canvas = ((W - 1) / 2.0, (H - 1) / 2.0)
    pivot_src = G.apply(G.invert(R), [pivot_canvas])[0]  # point that R puts on the anchor
    w = release_weights(n, hold, release, easing)
    Rs = [G.interpolate_about(R, G.identity(), float(wk), pivot_src) for wk in w]
    # coverage clamp
    z = np.array([G.min_cover_zoom(G.compose(Rk, b_to_canvas), b_wh, canvas_wh, pivot_canvas) for Rk in Rs])
    z = np.where(np.isfinite(z), z, 4.0)
    if (z > 1.0 + 1e-6).any():
        raw = np.log(z)
        zs = raw.copy()
        h = min(hold, n)
        # smooth only the moving part: the locked hold frames keep exactly R (plus their own raw clamp)
        tail = raw[h:]
        if len(tail):
            t = tail.copy()
            for _ in range(3):
                t = np.maximum(gaussian_filter1d(t, 2.0, mode="nearest"), tail)
            t = np.maximum(gaussian_filter1d(t, 1.0, mode="nearest"), tail)
            zs[h:] = t
        Rs = [G.compose(G.similarity_about(pivot_canvas, float(zk)), Rk) for zk, Rk in zip(zs, Rs)]
        z = np.exp(zs)
    log = {"weight_native": w.tolist(), "extra_zoom": z.tolist(),
           "params": [list(G.decompose(Rk)) for Rk in Rs]}
    return Rs, log


def check_monotone(Rs: list[np.ndarray], pivot_canvas) -> bool:
    """Distance of each R_k from identity (pivot displacement + |log s| + |theta|) is non-increasing."""
    d = []
    for Rk in Rs:
        p = G.SimParams.of(Rk)
        q = G.apply(Rk, [pivot_canvas])[0] - np.asarray(pivot_canvas)
        d.append(np.linalg.norm(q) + 100 * abs(p.log_s) + 100 * abs(p.theta))
    d = np.asarray(d)
    return bool((np.diff(d) <= 1e-6 * max(1.0, d.max())).all())
