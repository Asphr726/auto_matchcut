"""Dynamic bidirectional foreground warp.

For each transition frame both *current* source frames are warped from their own
tracked landmark geometry to the common intermediate geometry
``P_mid = (1 - s) * P_A + s * P_B`` (fixed mesh): the
premultiplied colour Q and coverage a are warped together (bilinear interpolation of
premultiplied values is the correct one). Both source videos keep playing.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import mesh as MS


@dataclass
class Layer:
    Q: np.ndarray        # (H, W, 3) premultiplied linear colour
    m: np.ndarray        # (H, W) coverage
    valid: np.ndarray    # (H, W) source-domain validity (1 where the pre-image is inside the source frame)


def warp_foreground(mesh: MS.Mesh, Q: np.ndarray, alpha: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray,
                    ids_bbox=None, backend: str = "piecewise_affine", src_valid: np.ndarray | None = None
                    ) -> tuple[Layer, dict]:
    """Warp premultiplied colour Q + alpha from ``src_pts`` geometry to ``dst_pts``.
    ``src_valid`` (optional, [0, 1]) marks source pixels that are not real subject texture
    (e.g. under a burned-in subtitle); they count as outside the source domain."""
    H, W = alpha.shape
    chans = [Q, alpha[..., None]] + ([src_valid[..., None]] if src_valid is not None else [])
    stack = np.concatenate(chans, axis=2).astype(np.float32)
    info = {"jacobian_ok": True}
    if backend == "tps":
        ids, bbox = ids_bbox if ids_bbox is not None else MS.raster_ids(mesh, dst_pts, (H, W))
        if ids.size == 0:
            mx = my = None
        else:
            sup = np.zeros((H, W), bool)
            x0, y0, x1, y1 = bbox
            sup[y0:y1, x0:x1] = ids >= 0
            mx, my, _, bbox, jac = MS.tps_maps(src_pts, dst_pts, (H, W), sup, bbox)
            info["jacobian_ok"] = jac
    else:
        mx, my, _, bbox = MS.warp_maps(mesh, src_pts, dst_pts, (H, W), ids_bbox)
    out, valid = MS.remap_layer(stack, mx, my, bbox, (H, W))
    if src_valid is not None:
        valid = valid * np.clip(out[..., 4], 0, 1)
    return Layer(Q=out[..., :3], m=np.clip(out[..., 3], 0, 1), valid=valid), info


def rigid_layer(Q: np.ndarray, alpha: np.ndarray, M: np.ndarray) -> Layer:
    """Similarity-warped layer for the rigid (degraded) subject dissolve."""
    H, W = alpha.shape
    stack = np.concatenate([Q, alpha[..., None]], axis=2).astype(np.float32)
    out = cv2.warpAffine(stack, M[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = cv2.warpAffine(np.ones((H, W), np.float32), M[:2], (W, H), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return Layer(Q=out[..., :3], m=np.clip(out[..., 3], 0, 1), valid=ones)
