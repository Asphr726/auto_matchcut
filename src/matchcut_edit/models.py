"""Pretrained models (inference only, public weights; see THIRD_PARTY.md).

* DINOv2-B (facebook/dinov2-base, Apache-2.0): patch tokens for semantic layout
  similarity + cross-scene semantic correspondences; mean token for pruning.
* BiRefNet_lite (ZhengPeng7/BiRefNet_lite, MIT): prompt-free salient-object mask used
  as the automatic *anchor* when no bbox/mask is supplied.

Both are optional: every caller degrades gracefully (terms dropped + weights
renormalised) when ``torch``/weights are unavailable.
"""
from __future__ import annotations

import os
import warnings
from functools import lru_cache

import numpy as np


def device():
    import torch

    want = os.environ.get("MATCHCUT_DEVICE")
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return os.environ.get("MATCHCUT_NO_MODELS", "0") != "1"
    except Exception:
        return False


@lru_cache(maxsize=1)
def _dino():
    import torch
    from transformers import AutoModel

    name = os.environ.get("MATCHCUT_DINO", "facebook/dinov2-base")
    m = AutoModel.from_pretrained(name).eval().to(device())
    return m, torch


IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def dino_patch_features(frames: np.ndarray, patch_h: int = 18, batch: int = 8) -> np.ndarray:
    """frames: (N,H,W,3) uint8 RGB. Returns (N, gh, gw, C) L2-normalised patch tokens,
    with gh = patch_h and gw chosen to keep the aspect ratio (patch size 14)."""
    import cv2

    m, torch = _dino()
    N, H, W = frames.shape[:3]
    gh = patch_h
    gw = max(1, int(round(gh * W / H)))
    size = (gw * 14, gh * 14)
    outs = []
    with torch.no_grad():
        for k in range(0, N, batch):
            x = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames[k:k + batch]])
            x = (x.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
            t = torch.from_numpy(x).permute(0, 3, 1, 2).to(device())
            hs = m(pixel_values=t).last_hidden_state  # (B, 1 + gh*gw [+ registers], C)
            tok = hs[:, -gh * gw:, :]
            tok = torch.nn.functional.normalize(tok, dim=-1)
            outs.append(tok.reshape(len(x), gh, gw, -1).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


@lru_cache(maxsize=1)
def _birefnet():
    import torch
    from transformers import AutoModelForImageSegmentation

    name = os.environ.get("MATCHCUT_BIREFNET", "ZhengPeng7/BiRefNet_lite")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = AutoModelForImageSegmentation.from_pretrained(name, trust_remote_code=True)
    dev = device()
    m = m.eval().to(dev)
    return m, torch


def salient_masks(frames: np.ndarray, size: int = 1024, batch: int = 4) -> np.ndarray:
    """(N,H,W,3) uint8 -> (N,H,W) float32 saliency probability in [0,1]."""
    import cv2

    m, torch = _birefnet()
    dev = next(m.parameters()).device
    N, H, W = frames.shape[:3]
    outs = []
    with torch.no_grad():
        for k in range(0, N, batch):
            x = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames[k:k + batch]])
            x = (x.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
            t = torch.from_numpy(x).permute(0, 3, 1, 2).to(dev)
            pred = m(t)[-1].sigmoid().float().cpu().numpy()[:, 0]
            outs.extend(cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR) for p in pred)
    return np.stack(outs).astype(np.float32)
