"""Optional SAM 2.1 mask propagation through the morph window (``pip install .[sam2]``; a GPU is
recommended). Runs locally or on another machine, see ``backend.py``."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import backend, media


def propagate_masks(frames: np.ndarray, anchor_pos: int, anchor_mask: np.ndarray, tag: str = "clip",
                    cache_dir: str | None = None) -> dict[int, np.ndarray]:
    """frames: (T, H, W, 3) uint8 RGB window (canvas space); returns {window position: float mask}."""
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(frames[:: max(1, len(frames) // 8)]).tobytes()[:: 97])
    h.update((anchor_mask > 0.5).tobytes())
    h.update(str((frames.shape, anchor_pos)).encode())
    key = f"sam2_{tag}_{h.hexdigest()[:16]}"
    cache = Path(cache_dir or tempfile.gettempdir())
    cache.mkdir(parents=True, exist_ok=True)
    local = cache / f"{key}.npz"
    if not local.exists():
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / f"{key}.mp4"
            H, W = frames.shape[1:3]
            # an H.264 window (crf 12) is ~20x smaller than a JPEG folder (matters for a remote host)
            with media.VideoWriter(str(vid), (W - W % 2, H - H % 2), 24, crf=12, preset="veryfast") as wr:
                for f in frames:
                    wr.write(np.ascontiguousarray(f[: H - H % 2, : W - W % 2]))
            png = Path(td) / f"{key}.png"
            cv2.imwrite(str(png), ((anchor_mask[: H - H % 2, : W - W % 2] > 0.5) * 255).astype(np.uint8))
            backend.run_job("sam2_extract.py", ["--frames", vid.name, "--mask", png.name, "--anchor", str(anchor_pos),
                                                "--out", local.name], [vid, png], [local.name], cache, key)
    z = np.load(local)
    H, W = frames.shape[1:3]
    out = {}
    for i, m in zip(z["frame_indices"], z["masks"]):
        full = np.zeros((H, W), np.float32)
        full[: m.shape[0], : m.shape[1]] = m.astype(np.float32) / 255.0
        out[int(i)] = full
    return out
