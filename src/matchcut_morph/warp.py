"""Whole-frame similarity warp onto the output canvas."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import geometry as G


def warp(frame: np.ndarray, M: np.ndarray, canvas) -> np.ndarray:
    W, H = canvas
    s = math.exp(G.SimParams.of(M).log_s)
    interp = cv2.INTER_AREA if s < 0.75 else cv2.INTER_CUBIC
    if interp == cv2.INTER_AREA:
        # warpAffine does not support INTER_AREA; pre-shrink then warp
        f = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        M = G.compose(M, G.similarity(-math.log(s)))
        frame, interp = f, cv2.INTER_LINEAR
    # coverage is guaranteed by the geometry checks (pixel-centre convention); REPLICATE only affects the
    # half-pixel rim that interpolation kernels read past the last source pixel centre.
    return cv2.warpAffine(frame, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE)
