"""Reference speed ramps and DIS interpolation for person transitions."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def ramp(t, interval):
    t0, t1 = interval
    x = np.clip((t - t0) / (t1 - t0), 0, 1)
    return float(x * x * x * (x * (6 * x - 15) + 10))


@dataclass
class Timeline:
    ts: np.ndarray
    tau: np.ndarray
    Tf: np.ndarray
    Rint: int
    need_j: int
    user_last: int
    film_fps_unique: float
    output_fps: float = 30.0
    subject: bool = False

    @property
    def film_next_j(self):
        """Zero-based unique frame at which the native movie resumes."""
        if self.subject:
            # Subject rendering samples the nearest unique frame. Advance from
            # that actual sample and preserve the next output frame's cadence.
            position = self.Tf[-1] * self.film_fps_unique
            last = int(np.rint(position))
            next_at_cadence = int(np.rint(position + self.film_fps_unique / self.output_fps))
            return max(last + 1, next_at_cadence)
        return int(round(self.Tf[-1] * self.film_fps_unique + 0.8))

    def film_next(self, u_of_i):
        target = self.film_next_j
        return min(i for i, unique in u_of_i.items() if unique == target)

    def film_scan(self, geom) -> int:
        """Native B frames to scan from the key frame: the detection window, extended when the
        transition needs more unique frames than it holds (long edits). Two unique frames of slack
        cover the join; the reference (79 frames, 13 unique needed) keeps its exact window."""
        unique = max(self.need_j, self.film_next_j) + 2
        per_unique = geom.film_fps_native / self.film_fps_unique if geom.pulldown else 1.0
        return max(geom.pulldown_scan, int(np.ceil(unique * per_unique)) + 2)


def timeline(edit, geom):
    edit = edit.at_fps(geom.user_fps)
    ts = np.linspace(0, 1, edit.n)
    ru = np.array([1 - ramp(t, (0.0, edit.user_stop)) for t in ts])
    R = ru[:-1].sum()
    # An early key frame can leave less than one ramp's worth of footage.
    fps = edit.output_fps(geom.user_fps)
    Rint = min(int(round(R * geom.user_fps / fps)), geom.user_key_frame - 1)
    ru *= Rint * fps / geom.user_fps / R
    dt = 1.0 / fps
    tau = np.zeros(edit.n)
    tau[-1] = (geom.user_key_frame - 1) / geom.user_fps
    for k in range(edit.n - 2, -1, -1):
        tau[k] = tau[k + 1] - ru[k] * dt
    rf = np.array([ramp(t, edit.film_go) for t in ts])
    Tf = np.zeros(edit.n)
    for k in range(1, edit.n):
        Tf[k] = Tf[k - 1] + rf[k - 1] * dt
    need_j = int(np.ceil(Tf[-1] * geom.film_fps_unique)) + 1
    return Timeline(ts, tau, Tf, Rint, need_j,
                    geom.user_key_frame - Rint - 1, geom.film_fps_unique,
                    fps, edit.align == "subject")


class FlowInterpolator:
    """Interpolate frames from 1-based user and 0-based unique film sources."""

    def __init__(self, user, film, geom):
        self.user = user
        self.film = film
        self.geom = geom
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._flow = {}

    def _flow_pair(self, key, A, B, half):
        side = key[0]
        if side not in self._flow or self._flow[side][0] != key:
            ga = cv2.cvtColor(np.clip(A, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            gb = cv2.cvtColor(np.clip(B, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            if half:
                ga = cv2.resize(ga, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
                gb = cv2.resize(gb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            fab, fba = self.dis.calc(ga, gb, None), self.dis.calc(gb, ga, None)
            if half:
                fab = cv2.resize(fab, (A.shape[1], A.shape[0])) * 2
                fba = cv2.resize(fba, (A.shape[1], A.shape[0])) * 2
            self._flow[side] = (key, (fab, fba))
        return self._flow[side][1]

    def _interp(self, key, A, B, f, half=False):
        if f < 1e-3:
            return A
        if f > 1 - 1e-3:
            return B
        fab, fba = self._flow_pair(key, A, B, half)
        f = float(f)
        h, w = A.shape[:2]
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        Aw = cv2.remap(A, X - f * fab[..., 0], Y - f * fab[..., 1], cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT_101)
        Bw = cv2.remap(B, X - (1 - f) * fba[..., 0], Y - (1 - f) * fba[..., 1], cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT_101)
        return (1 - f) * Aw + f * Bw

    def user_at(self, tau):
        x = tau * self.geom.user_fps + 1
        i0 = int(np.floor(x + 1e-6))
        f = x - i0
        if i0 >= self.geom.user_key_frame:
            return self.user[self.geom.user_key_frame]
        return self._interp(("u", i0), self.user[i0], self.user[i0 + 1], f)

    def film_at(self, T):
        x = T * self.geom.film_fps_unique
        j0 = int(np.floor(x + 1e-6))
        f = x - j0
        return self._interp(("m", j0), self.film[j0], self.film[j0 + 1], f, half=True)
