"""Optional facial-feature correspondences for person subjects.

A silhouette-only correspondence leaves eyes, nose and mouth unaligned, so mid-morph faces
show two sets of features. When both anchor frames contain a face, MediaPipe Face Mesh (CPU;
``pip install .[face]``, or on another machine, see ``backend.py``) gives 478 points per face;
a sparse, stable subset is added as paired interior landmarks. Only two small JPEG crops of the
anchor frames are processed.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import backend

# In priority order: eye corners, mouth corners, nose wings, chin, nose bridge, forehead, jaw,
# brows. No iris centres / mid-lip / nose-tip points: they sit almost on the segment between two
# other points, and such needle triangles cannot be used (they would leave holes in the mesh).
FACE_IDS = [33, 133, 362, 263, 61, 291, 98, 327, 152, 168, 10, 234, 454, 172, 397, 70, 300, 107, 336]


def _crop(frame: np.ndarray, mask: np.ndarray, max_side: int = 640):
    ys, xs = np.nonzero(mask > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # the face is in the upper part of a person's mask; keep the top 60 % (whole width)
    y1 = y0 + max(int(0.6 * (y1 - y0)), min(y1 - y0, 64))
    px, py = int(0.15 * (x1 - x0)), int(0.1 * (y1 - y0))
    H, W = mask.shape
    x0, x1, y0, y1 = max(0, x0 - px), min(W, x1 + px), max(0, y0 - py), min(H, y1 + py)
    crop = frame[y0:y1, x0:x1]
    s = min(1.0, max_side / max(crop.shape[:2]))
    if s < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return crop, (x0, y0, x1 - x0, y1 - y0)


def detect_pair(frame_a, mask_a, frame_b, mask_b, cache_dir: str | None = None):
    """RGB uint8 canvas frames + masks -> (pts_a (N, 2), pts_b (N, 2), info) in canvas pixels,
    or (None, None, info) when a face is missing in either frame."""
    ca, ra = _crop(frame_a, mask_a)
    cb, rb = _crop(frame_b, mask_b)
    h = hashlib.sha1()
    for c in (ca, cb):
        h.update(np.ascontiguousarray(c[::3, ::3]).tobytes())
    key = f"face_{h.hexdigest()[:16]}"
    cache = Path(cache_dir or tempfile.gettempdir())
    cache.mkdir(parents=True, exist_ok=True)
    local = cache / f"{key}.json"
    if not local.exists():
        with tempfile.TemporaryDirectory() as td:
            pa, pb = Path(td) / f"{key}_a.jpg", Path(td) / f"{key}_b.jpg"
            cv2.imwrite(str(pa), cv2.cvtColor(ca, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(pb), cv2.cvtColor(cb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            backend.run_job("face_extract.py", ["--images", pa.name, pb.name, "--out", local.name], [pa, pb],
                            [local.name], cache, key, python_var="MATCHCUT_REMOTE_FACE_PYTHON")
    res = json.loads(local.read_text())
    la, lb = res.get(f"{key}_a.jpg"), res.get(f"{key}_b.jpg")
    info = {"face_a": la is not None, "face_b": lb is not None}
    if la is None or lb is None:
        return None, None, info

    def to_canvas(lms, crop, r):
        x0, y0, w, h = r
        P = np.asarray(lms, float)[FACE_IDS]
        return np.stack([x0 + P[:, 0] * w - 0.5, y0 + P[:, 1] * h - 0.5], 1)  # normalised -> pixel centres

    return to_canvas(la, ca, ra), to_canvas(lb, cb, rb), info


def select_pairs(pa, pb, mask_a, mask_b, erode_px: int = 3, min_sep_px: float = 4.0):
    """Keep pairs inside both subject masks and not too close to an already kept point."""
    k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    ea = cv2.erode((mask_a > 0.5).astype(np.uint8), k)
    eb = cv2.erode((mask_b > 0.5).astype(np.uint8), k)

    def inside(m, P):
        H, W = m.shape
        x = np.clip(np.rint(P[:, 0]).astype(int), 0, W - 1)
        y = np.clip(np.rint(P[:, 1]).astype(int), 0, H - 1)
        return m[y, x] > 0

    def seg_dist(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0)
        return float(np.linalg.norm(p - (a + t * ab))), float(np.linalg.norm(ab))

    def near_collinear(i, keep):
        for x in range(len(keep)):
            for y in range(x + 1, len(keep)):
                for P in (pa, pb):
                    d, L = seg_dist(P[i], P[keep[x]], P[keep[y]])
                    if d < max(3.0, 0.12 * L):
                        return True
        return False

    ok = inside(ea, pa) & inside(eb, pb)
    keep = []
    for i in np.flatnonzero(ok):
        if all(np.linalg.norm(pa[i] - pa[j]) >= min_sep_px and np.linalg.norm(pb[i] - pb[j]) >= min_sep_px
               for j in keep) and not near_collinear(i, keep):
            keep.append(i)
    return np.asarray(keep, int)
