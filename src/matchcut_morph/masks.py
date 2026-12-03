"""Mask I/O, feathering and temporal QA.

Masks are float32 coverage in [0, 1] in *display-oriented source* coordinates when
loaded; the renderer maps them into the common canvas with the same transform as the
source frames.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


class MaskError(ValueError):
    pass


def load_mask(path: str, size_wh: tuple[int, int]) -> np.ndarray:
    """Load a subject mask (PNG/JPG/TIFF: white = subject; an alpha channel is used only if it
    actually varies; NPY: bool, [0,1] float or 0-255) and resize it to ``size_wh`` if (and only
    if) the aspect ratio matches."""
    p = str(path)
    if p.lower().endswith(".npy"):
        try:
            m = np.load(p)
        except Exception as e:  # noqa: BLE001
            raise MaskError(f"cannot read mask {p}: {e}") from e
        if m.ndim == 3:
            m = m[..., 0] if m.shape[2] in (1, 3, 4) else m[0]
    else:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise MaskError(f"cannot read mask {p}")
        if img.ndim == 3 and img.shape[2] == 4 and img[..., 3].min() != img[..., 3].max():
            m = img[..., 3]
        elif img.ndim == 3:
            m = img[..., :3].max(axis=2)
        else:
            m = img
    if m.ndim != 2 or min(m.shape) < 2:
        raise MaskError(f"{p}: mask must be a 2-D image (got shape {m.shape})")
    m = _to_unit(m, p)
    return fit_mask(m, size_wh, name=p)


def _to_unit(m: np.ndarray, name: str) -> np.ndarray:
    if m.dtype == bool:
        return m.astype(np.float32)
    if np.issubdtype(m.dtype, np.integer):
        mx = 65535.0 if m.dtype == np.uint16 else 255.0
        if m.max() <= 1:          # 0/1 integer masks
            mx = 1.0
        return m.astype(np.float32) / mx
    m = m.astype(np.float32)
    if not np.isfinite(m).all():
        raise MaskError(f"{name}: mask contains NaN/inf")
    return m / 255.0 if m.max() > 1.0 + 1e-6 else m


def check_usable(m: np.ndarray, name: str):
    """Reject masks that cannot be a *subject* (empty or covering nearly the whole frame)."""
    frac = float((m > 0.5).mean())
    if frac < 1e-4:
        raise MaskError(f"{name}: mask is empty")
    if frac > 0.9:
        raise MaskError(f"{name}: mask covers {frac:.0%} of the frame - not a subject mask "
                        "(inverted, or an opaque alpha channel?)")


def fit_mask(m: np.ndarray, size_wh, name="mask") -> np.ndarray:
    W, H = size_wh
    h, w = m.shape[:2]
    if (w, h) != (W, H):
        if abs(w / h - W / H) > 0.01:
            raise MaskError(f"{name}: mask size {w}x{h} does not match the video aspect {W}x{H} "
                            "(masks must be in display-oriented source coordinates)")
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR if w < W else cv2.INTER_AREA)
    return np.clip(m, 0, 1).astype(np.float32)


def load_sequence(path: str, size_wh) -> dict[int, np.ndarray]:
    """Per-frame masks: ``.npz`` with ``masks`` (T,H,W) + ``frame_indices`` (T,) at the work fps,
    or a directory of ``<frame_index>.png`` files."""
    out: dict[int, np.ndarray] = {}
    if os.path.isdir(path):
        for f in sorted(Path(path).iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".npy") and f.stem.split("_")[-1].isdigit():
                out[int(f.stem.split("_")[-1])] = load_mask(str(f), size_wh)
    else:
        z = np.load(path)
        if "masks" not in z or "frame_indices" not in z:
            raise MaskError(f"{path}: npz needs 'masks' and 'frame_indices'")
        ms = z["masks"]
        if ms.ndim != 3:
            raise MaskError(f"{path}: 'masks' must be (T, H, W)")
        for i, m in zip(z["frame_indices"].tolist(), ms):
            out[int(i)] = fit_mask(_to_unit(m, path), size_wh, name=path)
    if not out:
        raise MaskError(f"no masks found in {path}")
    return out


def is_soft(m: np.ndarray) -> bool:
    """True if the mask already carries a soft edge (avoid a double feather)."""
    edge = (m > 0.02) & (m < 0.98)
    inside = m > 0.5
    return bool(inside.any() and edge.sum() > 0.5 * boundary_length(inside))


def boundary_length(binary: np.ndarray) -> float:
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in cs))


def feather(m: np.ndarray, px: float) -> np.ndarray:
    """Feather once at the final resolution (Gaussian sigma = px/2 on the binarised mask)."""
    if px <= 0 or is_soft(m):
        return m.astype(np.float32)
    b = (m > 0.5).astype(np.float32)
    return cv2.GaussianBlur(b, (0, 0), px / 2.0)


def main_component(m: np.ndarray, thr: float = 0.5) -> tuple[np.ndarray, dict]:
    """Largest connected component (holes filled) + topology stats."""
    b = (m > thr).astype(np.uint8)
    area = int(b.sum())
    if area == 0:
        return b, {"area": 0, "main_component_fraction": 0.0, "hole_fraction": 0.0, "n_components": 0}
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = (lab == k).astype(np.uint8)
    cs, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(main)
    cv2.drawContours(filled, cs, -1, 1, -1)
    holes = int(filled.sum() - main.sum())
    sig = [int(a) for a in stats[1:, cv2.CC_STAT_AREA] if a >= 0.01 * area]
    return filled, {"area": area, "main_component_fraction": float(main.sum() / area),
                    "hole_fraction": float(holes / max(filled.sum(), 1)), "n_components": len(sig)}


def drop_fragments(m: np.ndarray, min_frac: float, thr: float = 0.5) -> tuple[np.ndarray, int, float]:
    """Remove connected components smaller than ``min_frac`` of the largest one (stray specks,
    e.g. burned-in subtitle letters picked up by a matting tool). Returns (mask, n_removed,
    removed area fraction)."""
    b = (m > thr).astype(np.uint8)
    if min_frac <= 0 or not b.any():
        return m, 0, 0.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    small = [i + 1 for i, a in enumerate(areas) if a < min_frac * areas.max()]
    if not small:
        return m, 0, 0.0
    # soft edges belong to the component they touch: grow the removal region by 1 px
    rm = cv2.dilate(np.isin(lab, small).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rm &= ~cv2.dilate(np.isin(lab, [i for i in range(1, n) if i not in small]).astype(np.uint8),
                      np.ones((3, 3), np.uint8)).astype(bool)
    out = m.copy()
    out[rm] = 0
    return out, len(small), float(areas[[i - 1 for i in small]].sum() / areas.sum())


def truncation(m: np.ndarray, thr: float = 0.5) -> float:
    """Fraction of the subject's outline that lies on the frame border."""
    b = m > thr
    if not b.any():
        return 0.0
    border = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]]).sum()
    return float(border / max(boundary_length(b), 1.0))


def iou(m1: np.ndarray, m2: np.ndarray, thr: float = 0.5) -> float:
    a, b = m1 > thr, m2 > thr
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def temporal_qa(masks: list[np.ndarray] | np.ndarray) -> dict:
    """Consecutive-frame IoU and relative area change along a mask sequence."""
    ious, dA = [], []
    areas = [float((m > 0.5).sum()) for m in masks]
    for i in range(1, len(masks)):
        ious.append(iou(masks[i - 1], masks[i]))
        dA.append(abs(areas[i] - areas[i - 1]) / max(areas[i - 1], 1.0))
    return {"min_consecutive_iou": float(min(ious)) if ious else 1.0,
            "max_area_change": float(max(dA)) if dA else 0.0,
            "min_area_px": float(min(areas)) if areas else 0.0}
