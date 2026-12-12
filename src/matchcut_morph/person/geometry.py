"""Camera push and inverse TPS sampling in user-normalised coordinates."""
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from .config import PersonEdit
from .keyframes import KeyAnalysis, SourceGeometry

RAY_ANGLES = (-175, -150, -125, -100, -78)


def apply(matrix, points):
    return points @ matrix[:, :2].T + matrix[:, 2]


def inv(matrix):
    linear = np.linalg.inv(matrix[:, :2])
    return np.hstack([linear, (-linear @ matrix[:, 2])[:, None]])


def comp(a, b):
    return np.hstack([a[:, :2] @ b[:, :2], (a[:, :2] @ b[:, 2] + a[:, 2])[:, None]])


def ray_pts(mask, center, degrees=RAY_ANGLES):
    """Last head pixel on each ray, allowing short gaps inside the silhouette."""
    height, width = mask.shape
    points = []
    for angle in degrees:
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        last = None
        gap = 0
        for radius in np.arange(2, 700, 1.0):
            x, y = center + radius * direction
            if not (0 <= x < width - 1 and 0 <= y < height - 1):
                break
            if mask[int(round(y)), int(round(x))] > 0.5:
                last, gap = (x, y), 0
            elif last is not None:
                gap += 1
                if gap > 25:
                    break
        points.append(last)
    return points


def outer_ring(dw, dh):
    ring = []
    for x in np.linspace(-0.6 * dw, 1.6 * dw, 15):
        ring += [[x, -0.6 * dh], [x, 1.6 * dh]]
    for y in np.linspace(-0.6 * dh, 1.6 * dh, 11)[1:-1]:
        ring += [[-0.6 * dw, y], [1.6 * dw, y]]
    return np.array(ring)


def pix_design(w, h, dw):
    scale = dw / w
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return (x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5


def _warp_mask(analysis, s1inv, size, radius):
    u, m = analysis.u, analysis.m
    pm = cv2.warpAffine(np.maximum(m.person, m.headneck), s1inv.astype(np.float32), size)
    mask = (np.maximum(np.maximum(u.person, u.headneck), pm) > 0.4).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(radius) | 1,) * 2)
    return cv2.GaussianBlur(cv2.dilate(mask, kernel), (0, 0), radius * 0.6)


def _ray_angles(side):
    """Rotate rays for pronounced head roll, retaining the reference angles otherwise."""
    pose = (side.extra or {}).get("pose")
    if pose is not None and len(pose) >= 3 and np.isfinite(pose[2]) and abs(pose[2]) > 20:
        return np.asarray(RAY_ANGLES) + pose[2]
    return RAY_ANGLES


class Geometry:
    def __init__(self, analysis: KeyAnalysis, edit: PersonEdit, geom: SourceGeometry):
        u, m = analysis.u, analysis.m
        bu, bm = u.bbox, m.bbox
        cu = (bu[:2] + bu[2:]) / 2
        cm = (bm[:2] + bm[2:]) / 2
        ratio = float(np.sqrt(((bm[2] - bm[0]) * (bm[3] - bm[1])) /
                              ((bu[2] - bu[0]) * (bu[3] - bu[1]))))
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("face bounding boxes must have positive finite areas")
        self.warnings = []
        self.translation = abs(np.log(ratio)) < 0.02
        self.s = 1.0 if self.translation else min(ratio, 2.5)
        if ratio > 2.5:
            self.warnings.append(f"Face scale ratio {ratio:.3f} exceeds 2.5. "
                                 "Push-in capped at 2.5 with the remainder handled by TPS.")
        self.pullout = self.s < 1
        self.offset = cm - cu
        self.c = cu.copy() if self.translation else (cm - self.s * cu) / (1 - self.s)
        # Pull-outs use B coordinates as the common space. At the start A is
        # sampled through the inverse alignment; at the end B is unscaled.
        self.user_transform = self.Sfrac(0.0) if self.pullout else None
        self.S1 = self.Sfrac(1.0)
        s1inv = inv(self.S1)
        ru, rm = ray_pts(u.head, cu, _ray_angles(u)), ray_pts(m.head, cm, _ray_angles(m))
        pairs = [(p, q) for p, q in zip(ru, rm) if p is not None and q is not None]
        pu = np.array([p for p, _ in pairs]).reshape(-1, 2)
        pm = np.array([q for _, q in pairs]).reshape(-1, 2)
        self.CU = np.vstack([u.lmk106, u.shoulders, pu])
        if self.pullout:
            self.CU = apply(inv(self.user_transform), self.CU)
        self.CM = np.vstack([apply(s1inv, m.lmk106), apply(s1inv, m.shoulders), apply(s1inv, pm)])
        dw, dh = geom.design_w, geom.design_h
        self.ring = outer_ring(dw, dh)
        self.mask = None
        if edit.warp_mask > 0:
            if self.pullout:
                # Reuse the common-space mask builder with A and B exchanged.
                self.mask = _warp_mask(KeyAnalysis(u=m, m=u), inv(self.user_transform),
                                       (dw, dh), edit.warp_mask)
            else:
                self.mask = _warp_mask(analysis, s1inv, (dw, dh), edit.warp_mask)
        ow, oh = edit.res
        self.full = pix_design(ow, oh, dw)
        self.quarter = pix_design(ow // 4, oh // 4, dw)
        gx, gy = pix_design(ow // 12, oh // 12, dw)
        self.grid_shape = gx.shape
        self.grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)

    def Sfrac(self, e):
        if self.translation:
            return np.array([[1., 0., e * self.offset[0]], [0., 1., e * self.offset[1]]])
        se = self.s ** (e - 1 if self.pullout else e)
        x, y = self.c
        return np.array([[se, 0, x - se * x], [0, se, y - se * y]])

    def warp(self, camera, e, mu):
        total = comp(camera, self.Sfrac(e))
        inverse = inv(total)
        points = self.CU + mu * (self.CM - self.CU)
        ctrl = np.vstack([points, self.ring])
        qg = apply(inverse, self.grid)

        def displacement(target):
            delta = np.vstack([target - points, 0 * self.ring])
            return RBFInterpolator(ctrl, delta, kernel="thin_plate_spline", smoothing=2.0)(qg)

        du, dm = displacement(self.CU), displacement(self.CM)
        if self.mask is not None:
            mq = cv2.remap(self.mask, qg[:, 0].reshape(self.grid_shape).astype(np.float32),
                           qg[:, 1].reshape(self.grid_shape).astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1, 1)
            du, dm = du * mq, dm * mq
        center = apply(total, points[:106].mean(0, keepdims=True))[0]
        return FrameWarp(inverse, camera, self.S1, center, du, dm, self.grid_shape,
                         self.user_transform)


class SamplingMaps(NamedTuple):
    ux: np.ndarray
    uy: np.ndarray
    p1x: np.ndarray
    p1y: np.ndarray
    ptx: np.ndarray
    pty: np.ndarray


@dataclass
class FrameWarp:
    inverse: np.ndarray
    camera: np.ndarray
    S1: np.ndarray
    center: np.ndarray
    du: np.ndarray
    dm: np.ndarray
    grid_shape: tuple[int, int]
    user_transform: np.ndarray | None = None

    def maps(self, x, y) -> SamplingMaps:
        def resize(component):
            grid = component.reshape(self.grid_shape).astype(np.float32)
            return cv2.resize(grid, (x.shape[1], x.shape[0]))

        a, b = self.inverse
        qx = (a[0] * x + a[1] * y + a[2]).astype(np.float32)
        qy = (b[0] * x + b[1] * y + b[2]).astype(np.float32)
        ux, uy = qx + resize(self.du[:, 0]), qy + resize(self.du[:, 1])
        if self.user_transform is not None:
            ux = self.user_transform[0, 0] * ux + self.user_transform[0, 2]
            uy = self.user_transform[1, 1] * uy + self.user_transform[1, 2]
        mx, my = qx + resize(self.dm[:, 0]), qy + resize(self.dm[:, 1])
        # Film masks live at p1; only the picture follows the track to pT.
        p1x = self.S1[0, 0] * mx + self.S1[0, 2]
        p1y = self.S1[1, 1] * my + self.S1[1, 2]
        a, b = self.camera
        ptx = a[0] * p1x + a[1] * p1y + a[2]
        pty = b[0] * p1x + b[1] * p1y + b[2]
        return SamplingMaps(*(v.astype(np.float32) for v in (ux, uy, p1x, p1y, ptx, pty)))
