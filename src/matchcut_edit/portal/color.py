"""Global Reinhard colour transfer in Lab (fixed statistics -> no flicker)."""
from __future__ import annotations

import cv2
import numpy as np


def lab_stats(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    if mask is not None:
        lab = lab[mask.reshape(-1) > 0]
    return lab.mean(0), lab.std(0) + 1e-3


def stats_over(frames, masks=None) -> tuple[np.ndarray, np.ndarray]:
    mus, sds = [], []
    for k, f in enumerate(frames):
        mu, sd = lab_stats(f, None if masks is None else masks[k])
        mus.append(mu)
        sds.append(sd)
    return np.mean(mus, 0), np.mean(sds, 0)


def reinhard(rgb: np.ndarray, src: tuple, dst: tuple, strength: float, clamp=(0.5, 2.0)) -> np.ndarray:
    """Move ``rgb`` (with stats ``src``) toward stats ``dst`` by ``strength`` in [0,1]."""
    if strength <= 1e-4:
        return rgb
    mu_s, sd_s = src
    mu_d, sd_d = dst
    ratio = np.clip(sd_d / sd_s, *clamp)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    t = (lab - mu_s) * ratio + mu_d
    lab = (1 - strength) * lab + strength * t
    return cv2.cvtColor(np.clip(lab + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
