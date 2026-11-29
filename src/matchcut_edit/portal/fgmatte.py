"""Foreground (hand + arm + phone) mattes for the phone clip.

Model inference never runs on the laptop: frames are shipped to the GPU server
(``remote.py`` settings: MATCHCUT_REMOTE_HOST / _DIR / _GPUS / _HF_ENDPOINT), BiRefNet
runs there (``remote_matte.py``) and the result is cached locally as .npy keyed by
the frames' content, so renders after the first are offline.

The raw saliency is then cleaned up classically: restricted to the component that
contains the phone, unioned with the phone body (screen quad grown onto the bezel),
and lightly feathered.
"""
from __future__ import annotations

import hashlib
import os
import shlex
import tempfile
from pathlib import Path

import cv2
import numpy as np


def frames_key(frames: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(str(frames.shape).encode())
    h.update(np.ascontiguousarray(frames[:, ::8, ::8]).tobytes())
    return h.hexdigest()[:16]


def ensure_raw_mattes(clip: str, frames: np.ndarray, fps: float, dedup_mad: float,
                      cache_dir: str | Path) -> np.ndarray:
    """(N,H,W) float32 saliency for the de-duplicated CFR ``frames`` of ``clip``;
    computed remotely once (the server decodes the clip the same way), then cached."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = frames_key(frames)
    path = cache / f"fgmatte_{key}.npz"
    if not path.exists():
        from .. import remote
        from ..extract import file_digest

        host, rdir, gpus, hf = remote._cfg()
        q = shlex.quote
        job = f"{rdir}/portal_jobs/{key}"
        code = f"{rdir}/code_portal"  # separate from code/ so other checkouts' synced code is untouched
        pkg = Path(__file__).resolve().parent.parent
        rclip = f"{rdir}/clips/{file_digest(clip)}{Path(clip).suffix}"
        H, W = frames.shape[1:3]
        remote._run(["ssh", host, f"mkdir -p {q(job)} {q(code + '/matchcut_edit')} {q(rdir + '/clips')}"])
        remote._run(["rsync", "-a", "--exclude", "__pycache__", f"{pkg}/", f"{host}:{code}/matchcut_edit/"])
        remote._run(["rsync", "-a", os.path.abspath(clip), f"{host}:{rclip}"])
        offline = os.environ.get("MATCHCUT_HF_OFFLINE", "1")
        cmd = (f"cd {q(rdir)} && export HF_HOME={q(rdir + '/hf_cache')} HF_ENDPOINT={q(hf)} HF_HUB_OFFLINE={q(offline)} "
               f"PYTHONPATH={q(code)} CUDA_VISIBLE_DEVICES={q(gpus)} && .venv/bin/python -m "
               f"matchcut_edit.portal.remote_matte {q(rclip)} {fps:g} {W} {H} {dedup_mad:g} {q(job + '/mattes.npz')}")
        remote._run(["ssh", host, cmd])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "mattes.npz"
            remote._run(["rsync", "-a", f"{host}:{job}/mattes.npz", str(tmp)])
            os.replace(tmp, path)
    d = np.load(path)
    if int(d["n"]) != len(frames):
        raise RuntimeError(f"remote decode gave {int(d['n'])} frames, local {len(frames)} -- frame indices differ")
    return d["mattes"].astype(np.float32) / 255.0


def skin_alpha(rgb: np.ndarray, lo: float = 8.0, hi: float = 28.0) -> np.ndarray:
    f = rgb.astype(np.float32)
    a = np.clip((f[..., 0] - f[..., 1] - lo) / (hi - lo), 0, 1)
    return a * np.clip((f[..., 0] - f[..., 2] - lo) / (hi - lo), 0, 1)


def clean_mattes(raw: np.ndarray, quads: np.ndarray, frames: np.ndarray | None = None,
                 bg_boxes: list | None = None, shifts: np.ndarray | None = None,
                 bezel_px: float = 9.0) -> np.ndarray:
    """Keep only the salient component that contains the phone (drops stray blobs),
    force the screen itself to be foreground, and give background landmarks back to
    the background: inside each ``bg_boxes`` box (A frame-0 coords, moved by
    ``shifts[i]``), and more than ``bezel_px`` above the phone's top edge, only skin
    (the thumb) stays foreground. BiRefNet otherwise glues the spire just above the
    phone to the hand -- it would then grow with the hand instead of staying aligned."""
    from .screen import quad_matte

    N, H, W = raw.shape
    out = np.zeros_like(raw, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for i in range(N):
        scr = quad_matte(quads[i], (H, W), radius=0, inset=-2, feather=1)
        m = raw[i].copy()
        if bg_boxes and frames is not None:
            q = quads[i]
            a, b = q[0], q[1]
            u = (b - a) / np.linalg.norm(b - a)
            n = np.array([u[1], -u[0]])  # points up (away from the screen)
            above = ((xx - a[0]) * n[0] + (yy - a[1]) * n[1]) > bezel_px
            sk = skin_alpha(frames[i])
            dx, dy = (shifts[i] if shifts is not None else (0.0, 0.0))
            for (x0, y0, x1, y1) in bg_boxes:
                box = (xx >= x0 + dx) & (xx < x1 + dx) & (yy >= y0 + dy) & (yy < y1 + dy) & above
                m = np.where(box, np.minimum(m, sk), m)
        hard = ((m > 0.5) | (scr > 0.5)).astype(np.uint8)
        n_, lab = cv2.connectedComponents(cv2.dilate(hard, np.ones((5, 5), np.uint8)), connectivity=8)
        cq = np.round(quads[i].mean(0)).astype(int)
        keep = lab == lab[min(max(cq[1], 0), H - 1), min(max(cq[0], 0), W - 1)]
        out[i] = np.maximum(np.where(keep, m, 0.0), scr)
    return out


def inpaint_plate(rgb: np.ndarray, fg: np.ndarray, dilate_px: int = 9, scale: float = 0.5,
                  radius: int = 6) -> np.ndarray:
    """Background plate: the foreground region (dilated) filled by Telea inpainting at
    reduced resolution. Only seen where the dolly parallax uncovers it."""
    H, W = fg.shape
    m = cv2.dilate((fg > 0.3).astype(np.uint8) * 255, np.ones((2 * dilate_px + 1,) * 2, np.uint8))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = cv2.inpaint(small, ms, radius, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (W, H), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(rgb * (1 - a) + fill * a + 0.5, 0, 255).astype(np.uint8)
