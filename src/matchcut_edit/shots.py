"""Lightweight shot-boundary guard (PySceneDetect AdaptiveDetector-style).

Matched "clips" coming from upstream may still contain internal cuts (our real test
clips do). The cut search must keep A's tail segment and B's head segment inside a
single shot, otherwise the "match" is made with a frame the viewer never sees for
long. We only need a robust detector for hard cuts; fades/wipes are flagged by the
per-frame quality terms instead.
"""
from __future__ import annotations

import cv2
import numpy as np


def frame_change_scores(frames: np.ndarray) -> np.ndarray:
    """score[i] = content change between frame i-1 and i (score[0] = 0)."""
    n = len(frames)
    sc = np.zeros(n)
    prev_h = prev_g = None
    for i, f in enumerate(frames):
        small = cv2.resize(f, (96, max(2, int(96 * f.shape[0] / f.shape[1]))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        h /= h.sum() + 1e-9
        g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        if prev_h is not None:
            hist_d = 0.5 * np.abs(h - prev_h).sum()  # total variation in [0,1]
            pix_d = np.abs(g - prev_g).mean()
            sc[i] = 0.5 * hist_d + 0.5 * min(1.0, 4 * pix_d)
        prev_h, prev_g = h, g
    return sc


def detect_shots(frames: np.ndarray, min_shot_frames: int = 8, adaptive_ratio: float = 3.0,
                 min_score: float = 0.18, window: int = 4) -> list[tuple[int, int]]:
    """Return list of [start, end) frame ranges."""
    n = len(frames)
    sc = frame_change_scores(frames)
    cuts = []
    for i in range(1, n):
        lo, hi = max(1, i - window), min(n, i + window + 1)
        nb = np.concatenate([sc[lo:i], sc[i + 1:hi]])
        base = float(np.mean(nb)) if len(nb) else 0.0
        if sc[i] >= min_score and sc[i] >= adaptive_ratio * max(base, 0.02):
            if not cuts or i - cuts[-1] >= min_shot_frames:
                cuts.append(i)
    bounds = [0, *cuts, n]
    return [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]


def shot_of(shots: list[tuple[int, int]], i: int) -> tuple[int, int]:
    for s, e in shots:
        if s <= i < e:
            return s, e
    return shots[-1]


def frame_quality(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame luminance, sharpness (variance of Laplacian, normalised) and
    'flatness' (fraction of low-texture pixels) for penalising black/blur frames."""
    lum, sharp = [], []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        lum.append(g.mean() / 255.0)
        sharp.append(cv2.Laplacian(g, cv2.CV_32F).var())
    sharp = np.asarray(sharp)
    ref = np.percentile(sharp, 90) + 1e-6
    return {"luminance": np.asarray(lum), "sharpness": np.clip(sharp / ref, 0, 1)}
