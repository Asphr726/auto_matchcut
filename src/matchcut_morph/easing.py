"""Independent temporal controls.

``curve(u; start, end, ease) = ease(clamp((u-start)/(end-start), 0, 1))``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep(v):
    v = np.clip(v, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def smootherstep(v):
    v = np.clip(v, 0.0, 1.0)
    return v * v * v * (v * (6 * v - 15) + 10)


def linear(v):
    return np.clip(v, 0.0, 1.0)


EASE = {"smoothstep": smoothstep, "smootherstep": smootherstep, "linear": linear}


@dataclass
class Curve:
    start: float = 0.0
    end: float = 1.0
    easing: str = "smoothstep"

    def validate(self, name: str):
        from .config import ConfigError

        for v in (self.start, self.end):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ConfigError(f"{name}: start/end must be numbers (got {v!r})")
        if not isinstance(self.easing, str):
            raise ConfigError(f"{name}: easing must be a string")
        if not (0.0 <= self.start < self.end <= 1.0):
            raise ConfigError(f"{name}: need 0 <= start < end <= 1 (got start={self.start}, end={self.end})")
        if self.easing not in EASE:
            raise ConfigError(f"{name}: easing must be one of {sorted(EASE)} (got {self.easing!r})")

    def __call__(self, u):
        v = (np.asarray(u, dtype=np.float64) - self.start) / (self.end - self.start)
        out = EASE[self.easing](v)
        return float(out) if np.ndim(out) == 0 else out
