"""Output timeline: which A (phone) and B (film) frame each output frame shows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    t: int          # output frame index
    tau: int        # A frame (index into de-duplicated A frames)
    j: int          # B frame
    phase: str      # phone | push | tail
    u: float        # push-in progress in [0,1] (0 during phone, 1 during tail)


def dedup_frames(frames: np.ndarray, thresh: float, rel: float = 0.25) -> tuple[np.ndarray, list[int]]:
    """Drop frames that repeat their predecessor (VFR -> CFR padding, or re-encoded
    repeats). A frame is a repeat when its mean abs difference to the last kept frame
    is below max(thresh, rel * median consecutive difference)."""
    if len(frames) < 2:
        return frames, []
    d = [float(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16)).mean())
         for i in range(1, len(frames))]
    th = max(thresh, rel * float(np.median(d)))
    keep = [0]
    for i in range(1, len(frames)):
        if np.abs(frames[i].astype(np.int16) - frames[keep[-1]].astype(np.int16)).mean() > th:
            keep.append(i)
    dropped = [i for i in range(len(frames)) if i not in set(keep)]
    return frames[keep], dropped


def boomerang(n_src: int, n_out: int, hold: int = 1) -> list[int]:
    """0,1,..,n-1,(hold),n-2,..,0,0,.. -- forward then reversed, clamped at 0."""
    seq = list(range(n_src)) + [n_src - 1] * hold + list(range(n_src - 2, -1, -1))
    if len(seq) < n_out:
        seq += [0] * (n_out - len(seq))
    return seq[:n_out]


def build_timeline(n_a: int, n_b: int, fps: float, phone_s: float, push_s: float, b_start: int = 0,
                   turn_hold: int = 1) -> list[Frame]:
    n_out = n_b - b_start
    n_phone = int(round(phone_s * fps))
    n_push = int(round(push_s * fps))
    if n_phone + n_push > n_out:
        raise ValueError(f"B has {n_out} frames after b_start, need >= {n_phone + n_push}")
    taus = boomerang(n_a, n_phone + n_push, turn_hold)
    out = []
    for t in range(n_out):
        if t < n_phone:
            ph, u = "phone", 0.0
        elif t < n_phone + n_push:
            ph, u = "push", (t - n_phone + 1) / n_push  # the last push frame has u=1
        else:
            ph, u = "tail", 1.0
        tau = taus[t] if t < len(taus) else taus[-1]
        out.append(Frame(t, tau, b_start + t, ph, u))
    return out
