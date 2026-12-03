"""Procedural, copyright-free test pairs for the morph renderer (tests + demos).

Each scene returns frames and the *ground-truth* subject mask of every frame, so
tests can check silhouettes, clean backgrounds and tracking. Only the anchor-frame
masks are handed to the renderer (that is the real input contract).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from matchcut_morph import media


def _noise(h, w, scale, seed, amp=1.0):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (h // scale + 2, w // scale + 2))
    return amp * cv2.resize(n, (w + 2 * scale, h + 2 * scale), interpolation=cv2.INTER_CUBIC)


def cafe_background(w, h, seed=1):
    """Warm gradient + soft bokeh + wood-grain stripes (a big texture larger than the frame
    so the camera can pan over it)."""
    W, H = w + 200, h + 120
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack([150 + 50 * (y / H), 105 + 30 * (y / H), 70 + 10 * (x / W)], -1)
    grain = 10 * np.sin(x / 7.0 + 3 * np.sin(y / 40.0))[..., None] * (y > 0.62 * H)[..., None]
    img = base + grain + _noise(H, W, 24, seed, 7)[:H, :W, None]
    rng = np.random.default_rng(seed + 1)
    for _ in range(14):
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, 0.55 * H), rng.uniform(12, 40)
        col = np.array([255, 215, 150]) * rng.uniform(0.5, 0.9)
        disk = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (r * r)) ** 2)[..., None]
        img = img * (1 - 0.6 * disk) + 0.6 * disk * col
    return np.clip(img, 0, 255).astype(np.uint8)


def space_background(w, h, seed=2):
    W, H = w + 200, h + 120
    img = np.zeros((H, W, 3), np.float32)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img += np.stack([10 + 18 * (x / W), 12 + 8 * (y / H), 30 + 25 * (y / H)], -1)
    img += _noise(H, W, 40, seed, 6)[:H, :W, None] * np.array([0.6, 0.5, 1.0])
    rng = np.random.default_rng(seed)
    for _ in range(int(W * H / 900)):
        px, py = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        b = rng.uniform(120, 255)
        cv2.circle(img, (px, py), int(rng.choice([1, 1, 1, 2])), (b, b, b * 0.95), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


def moon_texture(r, seed=3):
    s = 2 * r + 1
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) - r
    base = 185 + _noise(s, s, max(2, r // 6), seed, 18)[:s, :s] + _noise(s, s, max(2, r // 20), seed + 1, 8)[:s, :s]
    rng = np.random.default_rng(seed)
    for _ in range(18):
        cx, cy, cr = rng.uniform(-0.8 * r, 0.8 * r), rng.uniform(-0.8 * r, 0.8 * r), rng.uniform(0.05, 0.2) * r
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / cr
        base = base - 45 * np.exp(-d ** 4) + 25 * np.exp(-((d - 1.05) / 0.15) ** 2)
    shade = np.clip(1.0 - 0.35 * ((x + 0.3 * r) ** 2 + (y + 0.3 * r) ** 2) / (r * r), 0.45, 1.0)
    g = np.clip(base * shade, 0, 255)
    return np.stack([g, g * 0.98, g * 0.93], -1)


def cup_texture(rx, ry, seed=4):
    """Top view of a coffee cup: white rim ring + brown coffee with crema swirl."""
    h, w = 2 * ry + 1, 2 * rx + 1
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    y, x = (y - ry) / ry, (x - rx) / rx
    r = np.sqrt(x * x + y * y)
    th = np.arctan2(y, x)
    coffee = np.stack([95 + 30 * np.sin(6 * r + 3 * th), 55 + 15 * np.sin(6 * r + 3 * th), 30 + 0 * r], -1)
    crema = np.exp(-((r - 0.45 - 0.08 * np.sin(4 * th)) / 0.12) ** 2)[..., None] * np.array([90, 70, 40])
    rim = (r > 0.8)[..., None]
    img = np.where(rim, np.array([238, 236, 230]) - 25 * (r[..., None] - 0.8) / 0.2, coffee + crema)
    return np.clip(img + _noise(h, w, 6, seed, 4)[:h, :w, None], 0, 255)


def _paste(frame, tex, mask_soft, cx, cy):
    """Alpha-composite a texture (centred at cx, cy) with an anti-aliased mask; returns the GT mask."""
    H, W = frame.shape[:2]
    th, tw = tex.shape[:2]
    M = np.float32([[1, 0, cx - (tw - 1) / 2], [0, 1, cy - (th - 1) / 2]])
    t = cv2.warpAffine(tex.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(mask_soft.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    frame[:] = (a[..., None] * t + (1 - a[..., None]) * frame).astype(np.float32)
    return a


def _ellipse_mask(rx, ry, ss=4):
    h, w = 2 * ry + 1, 2 * rx + 1
    big = np.zeros((h * ss, w * ss), np.uint8)
    cv2.ellipse(big, ((w * ss) // 2, (h * ss) // 2), (rx * ss, ry * ss), 0, 0, 360, 255, -1, cv2.LINE_AA)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _poly_mask(pts, size, ss=4):
    W, H = size
    big = np.zeros((H * ss, W * ss), np.uint8)
    cv2.fillPoly(big, [np.rint(np.asarray(pts) * ss).astype(np.int32)], 255, cv2.LINE_AA)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def star_points(cx, cy, r_out, r_in, k=5, rot=0.0):
    a = rot + np.arange(2 * k) * np.pi / k - np.pi / 2
    r = np.where(np.arange(2 * k) % 2 == 0, r_out, r_in)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


_obj_noise: dict = {}


def scene(kind: str, n: int, size=(640, 360), seed=0, motion=1.0):
    """Returns (frames uint8 list, gt masks float list)."""
    w, h = size
    frames, masks = [], []
    _obj_noise.clear()
    if kind == "cup":
        bg = cafe_background(w, h, seed + 1)
        rx, ry = int(0.20 * h), int(0.16 * h)  # slightly oblique (elliptical) cup
        tex, msk = cup_texture(rx, ry, seed), _ellipse_mask(rx, ry)
        for k in range(n):
            ox, oy = int(60 + motion * 1.2 * k), 40  # camera pans right over the cafe
            f = bg[oy:oy + h, ox:ox + w].astype(np.float32).copy()
            cx, cy = 0.40 * w + motion * 0.8 * k, 0.52 * h + motion * 0.3 * k
            masks.append(_paste(f, tex, msk, cx, cy))
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
    elif kind == "moon":
        bg = space_background(w, h, seed + 2)
        r = int(0.27 * h)
        tex, msk = moon_texture(r, seed + 3), _ellipse_mask(r, r)
        for k in range(n):
            ox, oy = 100 - int(motion * 0.6 * k), 60
            f = bg[oy:oy + h, ox:ox + w].astype(np.float32).copy()
            cx, cy = 0.60 * w - motion * 0.5 * k, 0.44 * h
            masks.append(_paste(f, tex, msk, cx, cy))
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
    elif kind in ("star", "circle", "ellipse", "blobs", "ring"):
        bg = cafe_background(w, h, seed + 5) if kind in ("star", "ellipse", "blobs") else space_background(w, h, seed + 6)
        for k in range(n):
            f = bg[60:60 + h, 100 - int(motion * 0.5 * k):100 - int(motion * 0.5 * k) + w].astype(np.float32).copy()
            cx, cy = 0.45 * w + motion * 1.5 * k, 0.5 * h
            if kind == "star":
                pts = star_points(cx, cy, 0.30 * h, 0.15 * h)
                m = _poly_mask(pts, (w, h))
                col = np.array([240, 200, 60])
            elif kind == "ellipse":
                m = np.zeros((h, w), np.float32)
                rx, ry = int(0.30 * h), int(0.18 * h)
                e = _ellipse_mask(rx, ry)
                m = cv2.warpAffine(e, np.float32([[1, 0, cx - rx], [0, 1, cy - ry]]), (w, h))
                col = np.array([90, 200, 240])
            elif kind == "circle":
                r = int(0.24 * h)
                e = _ellipse_mask(r, r)
                cx, cy = 0.55 * w - motion * 1.0 * k, 0.46 * h
                m = cv2.warpAffine(e, np.float32([[1, 0, cx - r], [0, 1, cy - r]]), (w, h))
                col = np.array([230, 230, 215])
            elif kind == "blobs":
                r = int(0.12 * h)
                e = _ellipse_mask(r, r)
                m = np.maximum(cv2.warpAffine(e, np.float32([[1, 0, cx - 1.6 * r - r], [0, 1, cy - r]]), (w, h)),
                               cv2.warpAffine(e, np.float32([[1, 0, cx + 1.6 * r - r], [0, 1, cy - r]]), (w, h)))
                col = np.array([240, 120, 90])
            else:  # ring
                r = int(0.25 * h)
                e = _ellipse_mask(r, r) - np.pad(_ellipse_mask(int(0.6 * r), int(0.6 * r)), r - int(0.6 * r))
                m = cv2.warpAffine(np.clip(e, 0, 1), np.float32([[1, 0, cx - r], [0, 1, cy - r]]), (w, h))
                col = np.array([200, 200, 255])
            # object-attached texture (moves with the subject so it is trackable)
            big = _obj_noise[kind] if kind in _obj_noise else _obj_noise.setdefault(kind, _noise(2 * h, 2 * w, 6, seed + 11, 1))
            M = np.float32([[1, 0, cx - w], [0, 1, cy - h]])
            n_ = cv2.warpAffine(big[:2 * h, :2 * w].astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
            tex = col[None, None] * np.clip(0.8 + 0.12 * n_[..., None], 0.4, 1.2)
            f = m[..., None] * tex + (1 - m[..., None]) * f
            masks.append(m.astype(np.float32))
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
    else:
        raise ValueError(kind)
    return frames, masks


def write_pair(out_dir: str, kind_a: str, kind_b: str, n_a: int = 72, n_b: int = 96, anchor_b: int = 48,
               size=(640, 360), fps: float = 24, edit: dict | None = None, pair_id: str | None = None,
               motion: float = 1.0) -> dict:
    """Writes a.mp4, b.mp4, mask_a.png (A's last frame), mask_b.png (B's anchor frame), pair.json
    and the ground-truth masks (gt_masks_*.npz). Returns the config dict."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    fa, ma = scene(kind_a, n_a, size, seed=1, motion=motion)
    fb, mb = scene(kind_b, n_b, size, seed=2, motion=motion)
    for name, frames in (("a.mp4", fa), ("b.mp4", fb)):
        with media.VideoWriter(str(d / name), size, fps, crf=10, preset="veryfast") as wr:
            for f in frames:
                wr.write(f)
    cv2.imwrite(str(d / "mask_a.png"), (ma[-1] > 0.5).astype(np.uint8) * 255)
    cv2.imwrite(str(d / "mask_b.png"), (mb[anchor_b] > 0.5).astype(np.uint8) * 255)
    np.savez_compressed(d / "gt_masks_a.npz", masks=(np.stack(ma) * 255).astype(np.uint8), frame_indices=np.arange(n_a))
    np.savez_compressed(d / "gt_masks_b.npz", masks=(np.stack(mb) * 255).astype(np.uint8), frame_indices=np.arange(n_b))
    cfg = {"pair_id": pair_id or f"{kind_a}_to_{kind_b}", "video_a": str(d / "a.mp4"), "video_b": str(d / "b.mp4"),
           "anchor_time_b_s": anchor_b / fps, "mask_a": str(d / "mask_a.png"), "mask_b": str(d / "mask_b.png"),
           "edit": edit or {}}
    (d / "pair.json").write_text(json.dumps(cfg, indent=2))
    return cfg
