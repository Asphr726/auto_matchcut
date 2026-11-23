"""Active-picture framing: letterbox detection, canvas planning, subtitle masking.

Film clips are often letterboxed (black bars burned into a 16:9 file) and carry
burned-in subtitles. Bars produce the strongest straight edges in the frame and
subtitles produce dense text edges; both would dominate a structure-based aligner,
so all analysis/alignment works on the *active picture* and ignores subtitle bands.

Canvas: by default the alignment canvas has A's active aspect ratio (A keeps its own
framing, as in the source film) and is letterboxed into the requested output size
(e.g. 2.35:1 picture centred in 1280x720 with black bars, exactly like the source).
``canvas_mode="fill"`` uses the whole output frame instead (cover crop).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def detect_active_area(frames: np.ndarray, thresh: int = 24, min_bar: float = 0.02) -> tuple[float, float, float, float]:
    """Normalised (x0, y0, x1, y1) of the active picture inside burned-in black bars.

    Robust to subtitles inside the bars (per-row 25th percentile over columns, then the
    95th percentile over time) and to dark picture content (bars must exist on *both*
    opposite sides, each > ``min_bar`` of the frame)."""
    f = frames if frames.ndim == 4 else frames[..., None]
    lum = f.max(axis=3).astype(np.float32)  # (N,H,W)
    N, H, W = lum.shape
    idx = np.linspace(0, N - 1, min(N, 64)).astype(int)
    L = lum[idx]
    # 25th percentile across the row ignores text covering up to ~75% of the bar width
    row = np.percentile(np.percentile(L, 25, axis=2), 95, axis=0)   # (H,)

    def bars(prof, n):
        dark = prof <= thresh
        a = 0
        while a < n and dark[a]:
            a += 1
        b = n
        while b > a and dark[b - 1]:
            b -= 1
        top, bot = a, n - b
        if top >= min_bar * n and bot >= min_bar * n and b - a >= 0.3 * n:
            return a + 1, b - 1  # 1-px safety margin
        return 0, n

    y0, y1 = bars(row, H)
    # columns are judged only inside the active rows (letterbox rows would make every column look dark)
    col = np.percentile(np.percentile(L[:, y0:y1], 25, axis=1), 95, axis=0)   # (W,)
    x0, x1 = bars(col, W)
    return (float(x0 / W), float(y0 / H), float(x1 / W), float(y1 / H))


def crop_px(box_norm, wh) -> tuple[int, int, int, int]:
    """Normalised box -> integer (x0, y0, x1, y1) pixel crop for an image of size wh."""
    W, H = wh
    x0, y0, x1, y1 = box_norm
    return (int(round(x0 * W)), int(round(y0 * H)), int(round(x1 * W)), int(round(y1 * H)))


def apply_crop(img: np.ndarray, box_norm) -> np.ndarray:
    """Crop the spatial axes of (H,W), (H,W,3), (N,H,W) or (N,H,W,C) arrays."""
    if img.ndim == 2:
        H, W = img.shape
        sl = lambda y0, y1, x0, x1: img[y0:y1, x0:x1]  # noqa: E731
    elif img.ndim == 3 and img.shape[-1] in (3, 4):
        H, W = img.shape[:2]
        sl = lambda y0, y1, x0, x1: img[y0:y1, x0:x1, :]  # noqa: E731
    elif img.ndim == 3:
        H, W = img.shape[1:]
        sl = lambda y0, y1, x0, x1: img[:, y0:y1, x0:x1]  # noqa: E731
    elif img.ndim == 4:
        H, W = img.shape[1:3]
        sl = lambda y0, y1, x0, x1: img[:, y0:y1, x0:x1, :]  # noqa: E731
    else:
        raise ValueError(f"unsupported shape {img.shape}")
    x0, y0, x1, y1 = crop_px(box_norm, (W, H))
    return sl(y0, y1, x0, x1)


@dataclass
class CanvasPlan:
    output_wh: tuple[int, int]   # final encoded frame size
    canvas_wh: tuple[int, int]   # active alignment/render canvas
    offset: tuple[int, int]      # where the canvas sits inside the output frame


def plan_canvas(a_active_wh, output_wh, mode: str = "match_a") -> CanvasPlan:
    W, H = output_wh
    if mode == "fill":
        return CanvasPlan(output_wh, (W, H), (0, 0))
    aw, ah = a_active_wh
    asp = aw / ah
    if asp >= W / H:
        cw, ch = W, min(H, _even(W / asp))
    else:
        cw, ch = min(W, _even(H * asp)), H
    return CanvasPlan(output_wh, (cw, ch), ((W - cw) // 2, (H - ch) // 2))


def place(canvas_img: np.ndarray, plan: CanvasPlan) -> np.ndarray:
    if plan.canvas_wh == plan.output_wh:
        return canvas_img
    W, H = plan.output_wh
    out = np.zeros((H, W, 3), np.uint8)
    ox, oy = plan.offset
    cw, ch = plan.canvas_wh
    out[oy:oy + ch, ox:ox + cw] = canvas_img
    return out


def detect_subtitles(frames: np.ndarray, sample: int = 24) -> list[tuple[float, float, float, float]]:
    """Heuristic burned-in subtitle detector on (cropped) analysis frames.

    Looks in the lower 40% for rows of small, bright, high-contrast blobs (white text
    with dark outline) that line up horizontally in several frames. Returns
    normalised ignore boxes (usually one band) or [].
    """
    n, H, W = frames.shape[:3]
    idx = np.linspace(0, n - 1, min(n, sample)).astype(int)
    found = []
    layouts = []
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, W // 40), max(3, H // 30)))
    for i in idx:
        g = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
        m = ((th > 50) & (g > 170)).astype(np.uint8)
        m[: int(0.6 * H)] = 0
        nc, lab, st, cen = cv2.connectedComponentsWithStats(m)
        boxes = [(st[c], cen[c]) for c in range(1, nc)
                 if 0.012 * H <= st[c][3] <= 0.09 * H and st[c][2] <= 0.06 * W and st[c][4] >= 2]
        if len(boxes) < 5:
            continue
        ys = np.array([c[1] for _, c in boxes])
        med = np.median(ys)
        line = [(s, c) for s, c in boxes if abs(c[1] - med) < 0.05 * H]
        if len(line) < 5:
            continue
        xs = [s[0] for s, _ in line] + [s[0] + s[2] for s, _ in line]
        x0, x1 = min(xs), max(xs)
        if not (0.1 * W <= x1 - x0 <= 0.75 * W) or abs((x0 + x1) / 2 - W / 2) > 0.12 * W:  # centred text line
            continue
        y0 = min(s[1] for s, _ in line)
        y1 = max(s[1] + s[3] for s, _ in line)
        found.append((x0, y0, x1, y1))
        layouts.append(np.sort(np.array([c[0] for _, c in line])))
    if len(found) < max(3, len(idx) // 6):
        return []
    # subtitles change over time (text appears/disappears or changes); a static row of lit windows does not
    if len(found) == len(idx):
        sig = [tuple(np.round(l / (0.02 * W)).astype(int)) for l in layouts]
        if len(set(sig)) <= max(1, len(sig) // 8):
            return []
    F = np.array(found, float)
    cy = (F[:, 1] + F[:, 3]) / 2
    keep = F[np.abs(cy - np.median(cy)) < 0.06 * H]  # subtitles stay on the same baseline
    if len(keep) < max(3, len(idx) // 6):
        return []
    x0, y0 = keep[:, 0].min(), keep[:, 1].min()
    x1, y1 = keep[:, 2].max(), keep[:, 3].max()
    if (y1 - y0) > 0.3 * H or (x1 - x0) > 0.85 * W:
        return []
    pad_y, pad_x = 0.03 * H, 0.04 * W
    return [(float(max(0, x0 - pad_x) / W), float(max(0, y0 - pad_y) / H),
             float(min(W, x1 + pad_x) / W), float(min(H, y1 + pad_y) / H))]
