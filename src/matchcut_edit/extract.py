"""Model feature extraction (meant to run on the GPU server; see ``remote.py``).

For each clip it decodes CFR frames exactly like the local pipeline (same ffmpeg
filter chain -> same frame indices), then stores

* ``dino_patch``  (N, 18, gw, D) float16: DINOv2-B patch tokens projected by a PCA
  shared by all clips of the call (so cross-clip cosine similarities stay valid),
  re-normalised.
* ``dino_global`` (N, 768) float16: mean patch token (translation-tolerant
  descriptor for pruning).
* ``saliency``    (N, h, w) uint8: BiRefNet_lite salient-object probability x 255 at
  analysis resolution.
* ``fingerprint`` (N,) float32: mean intensity of each analysis frame, compared
  against the local decode to guarantee frame-index agreement.

Usage: ``python -m matchcut_edit.extract --out DIR --fps 24 --width 320 clip1.mp4 ...``
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import media, models


def file_digest(path: str) -> str:
    import hashlib

    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def group_digest(paths) -> str:
    import hashlib

    return hashlib.sha1("|".join(sorted(file_digest(p) for p in paths)).encode()).hexdigest()[:10]


def feature_name(path: str, group: str, fps: float, width: int, pca_dim: int) -> str:
    """The PCA basis is shared by the clips of one call, so the group is part of the key."""
    return f"feat_{file_digest(path)}_g{group}_{fps:g}_{width}_{pca_dim}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--model-width", type=int, default=640, help="decode width fed to the models")
    ap.add_argument("--pca-dim", type=int, default=128)
    ap.add_argument("--no-saliency", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = models.device()
    print(f"[extract] device={dev}", flush=True)

    per = []
    for clip in a.clips:
        info = media.probe(clip)
        an = media.read_frames(clip, a.fps, media.analysis_size(info, a.width))
        hi = media.read_frames(clip, a.fps, media.analysis_size(info, a.model_width))
        n = min(len(an), len(hi))
        an, hi = an[:n], hi[:n]
        t = time.time()
        tok = models.dino_patch_features(hi, patch_h=18)
        print(f"[extract] {Path(clip).name}: {n} frames, dino {tok.shape} {time.time() - t:.1f}s", flush=True)
        sal = None
        if not a.no_saliency:
            t = time.time()
            sal_hi = models.salient_masks(hi)
            import cv2

            sal = np.stack([cv2.resize(s, (an.shape[2], an.shape[1]), interpolation=cv2.INTER_AREA) for s in sal_hi])
            sal = (np.clip(sal, 0, 1) * 255).round().astype(np.uint8)
            print(f"[extract]   saliency {sal.shape} {time.time() - t:.1f}s", flush=True)
        per.append((clip, an, tok, sal, info))

    # shared PCA over all clips' patch tokens
    allt = np.concatenate([p[2].reshape(-1, p[2].shape[-1]) for p in per])
    rng = np.random.default_rng(0)
    sub = allt[rng.choice(len(allt), size=min(len(allt), 60000), replace=False)]
    mu = sub.mean(0)
    _, _, Vt = np.linalg.svd(sub - mu, full_matrices=False)
    P = Vt[: a.pca_dim].T
    group = group_digest(a.clips)
    for clip, an, tok, sal, info in per:
        glob_ = tok.reshape(len(tok), -1, tok.shape[-1]).mean(1)
        glob_ /= np.linalg.norm(glob_, axis=1, keepdims=True) + 1e-9
        proj = (tok - mu) @ P
        proj /= np.linalg.norm(proj, axis=-1, keepdims=True) + 1e-9
        name = feature_name(clip, group, a.fps, a.width, a.pca_dim)
        np.savez_compressed(out / name, dino_patch=proj.astype(np.float16), dino_global=glob_.astype(np.float16),
                            saliency=sal if sal is not None else np.zeros((0,), np.uint8),
                            fingerprint=an.reshape(len(an), -1).mean(1).astype(np.float32),
                            meta=json.dumps({"clip": Path(clip).name, "n": len(an), "fps": a.fps, "width": a.width,
                                             "dino": "facebook/dinov2-base", "saliency": "ZhengPeng7/BiRefNet_lite",
                                             "pca_dim": a.pca_dim, "device": str(dev)}))
        print(f"[extract] wrote {name}", flush=True)
    print(f"[extract] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
