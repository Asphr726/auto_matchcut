"""Screen-space elements of real footage that are not part of the scene.

* Burned-in overlays (subtitles, watermarks): pixels that stay fixed on screen while the
  scene around them moves. They must not be tracked (zero motion), warped with the subject
  or smeared into clean plates; the renderer keeps them screen-fixed and fades them with
  their clip's background, and inpaints them out of the subject layer.
* A subtitle band crossing the subject splits its mask into pieces; ``bridge_mask`` closes
  the gap across the band only.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_static_overlay(frames: np.ndarray, still_std: float = 3.0, moving_std: float = 8.0,
                          min_area_px: int = 30) -> tuple[np.ndarray, dict]:
    """Burned-in text / logos: pixels that are (nearly) constant through the frames, sharp and
    bright or outlined, while their neighbourhood moves. ``frames``: (T, H, W, 3) uint8.

    Returns (float mask in [0, 1], stats). Empty when the camera and scene are static (no
    evidence separates an overlay from a still scene then)."""
    T, H, W = frames.shape[:3]
    if T < 6:
        return np.zeros((H, W), np.float32), {"reason": "too few frames"}
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]).astype(np.float32)
    std = g.std(0)
    mean = g.mean(0)
    k = max(15, int(0.04 * H) | 1)
    neigh = cv2.blur(std, (k, k))
    moving = neigh > moving_std
    if moving.mean() < 0.15:
        return np.zeros((H, W), np.float32), {"reason": "scene too static to separate overlays"}
    still = std < still_std
    gx = cv2.Sobel(mean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean, cv2.CV_32F, 0, 1, ksize=3)
    sharp = cv2.dilate((np.hypot(gx, gy) > 60).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    bright = mean > 170
    cand = (still & moving & sharp & (bright | (np.hypot(gx, gy) > 60))).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area_px
    # text comes in lines: group glyphs by dilating horizontally. A group counts as an overlay
    # only if it is line-shaped (wide, with height; long 1-3 px lines are bar / frame edges) and
    # made of several glyphs (clipped highlights are static too, but come as single blobs)
    grp = cv2.dilate(keep[lab].astype(np.uint8), np.ones((5, 25), np.uint8))
    ng, glab, gst, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    glyphs = np.bincount(glab[keep[lab]].ravel(), minlength=ng) if keep.any() else np.zeros(ng, int)
    n_glyphs = np.zeros(ng, int)
    for gi in range(1, ng):
        n_glyphs[gi] = len(np.unique(lab[(glab == gi) & keep[lab]]))
    gw, gh = gst[:, cv2.CC_STAT_WIDTH], gst[:, cv2.CC_STAT_HEIGHT]
    gk = (gst[:, cv2.CC_STAT_AREA] >= 6 * min_area_px) & (gh >= 10) & (gw >= 3 * gh) & (n_glyphs >= 4) & (glyphs > 0)
    gk[0] = False
    m = keep[lab] & gk[glab]
    # inside detected text lines, take every static bright stroke and the dark outline next to it
    # (glyphs over a static patch of background fail the "moving neighbourhood" test above)
    if m.any():
        ys, xs = np.nonzero(m)
        line = np.zeros((H, W), bool)
        for y0, y1 in text_bands(m.astype(np.float32), pad=6):
            cols = xs[(ys >= y0) & (ys < y1)]
            if len(cols):
                # bilingual subtitles: the second line sits right below (often in a smaller font)
                line[y0:min(H, y1 + (y1 - y0)), max(0, cols.min() - 40):min(W, cols.max() + 40)] = True
        stroke = line & (std < 2 * still_std) & (mean > 150)
        outline = cv2.dilate(stroke.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & line & (std < 3 * still_std)
        m = m | stroke | outline
    # cover the glyphs' dark outline / shadow too (inpainting only the fill leaves "negative" text)
    m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (5, 5), 1.0)
    return np.clip(m, 0, 1), {"area_fraction": float((m > 0.5).mean()), "frames": int(T)}


def text_bands(overlay: np.ndarray, min_row_frac: float = 0.01, pad: int = 4) -> list[tuple[int, int]]:
    """Horizontal row ranges occupied by overlay lines (e.g. subtitle lines)."""
    H, W = overlay.shape
    rows = (overlay > 0.5).sum(1) > min_row_frac * W
    bands, y = [], 0
    while y < H:
        if rows[y]:
            y0 = y
            while y < H and rows[y]:
                y += 1
            bands.append((max(0, y0 - pad), min(H, y + pad)))
        y += 1
    # merge bands closer than 2 * pad (two subtitle lines)
    out = []
    for b in bands:
        if out and b[0] - out[-1][1] <= 2 * pad:
            out[-1] = (out[-1][0], b[1])
        else:
            out.append(b)
    return out


def _n_significant(b: np.ndarray, frac: float = 0.01) -> int:
    n, _, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0
    a = st[1:, cv2.CC_STAT_AREA]
    return int((a >= frac * a.max()).sum())


def bridge_mask(mask: np.ndarray, overlay: np.ndarray, max_gap: int | None = None) -> tuple[np.ndarray, int]:
    """Close the gap an overlay band (a subtitle line) cuts through a subject mask. Applied
    only when the band actually splits the mask into pieces; only pixels inside the band rows
    are added. Returns (mask, added pixel count)."""
    bands = text_bands(overlay)
    if not bands:
        return mask, 0
    b = (mask > 0.5).astype(np.uint8)
    out = mask.copy()
    added = 0
    for y0, y1 in bands:
        gap = (y1 - y0) + 6 if max_gap is None else max_gap
        closed = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((gap | 1, 1), np.uint8))
        # also bridge small horizontal notches left by glyph outlines inside the band
        closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        band = np.zeros_like(b, bool)
        band[y0:y1] = True
        add = band & (closed > 0) & (b == 0)
        trial = b | add
        if not add.any() or _n_significant(trial) >= _n_significant(b):
            continue
        out[add] = 1.0
        b = trial.astype(np.uint8)
        added += int(add.sum())
    return out, added


def inpaint_overlay(img: np.ndarray, overlay: np.ndarray, region: np.ndarray | None = None,
                    radius: int = 3) -> np.ndarray:
    """Remove overlay pixels (within ``region`` if given) from an RGB uint8 image."""
    m = overlay > 0.25
    if region is not None:
        m &= region > 0
    if not m.any():
        return img
    ys, xs = np.nonzero(m)
    pad = 3 * radius + 2
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad + 1)
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.inpaint(np.ascontiguousarray(img[y0:y1, x0:x1]), m[y0:y1, x0:x1].astype(np.uint8),
                                    radius, cv2.INPAINT_TELEA)
    return out
