"""Linear-light colour, premultiplied foreground layers and compositing.

    Q = premultiplied foreground colour (= m * F), m = coverage
    result_linear = Q + (1 - m) * G          (never multiply Q by m again)

Premultiplied subject colour is *un-mixed* against the clip's clean plate on the given
(anti-aliased, NOT feathered) mask, Q = I - (1 - a) G (clipped to the valid range
[0, a]), so soft edges never carry the old background into the morph (no halos), and
at u = 0 the composite Q + (1-a) G reproduces the source exactly.

The artistic edge feather is applied ONCE, per frame, to the final blended coverage
(``feather_layer``) with a width that ramps up from 0 at the endpoints, so the
endpoints stay exact and there is no double feather.
"""
from __future__ import annotations

import cv2
import numpy as np

_LUT = None


def srgb_to_linear(img_u8: np.ndarray) -> np.ndarray:
    global _LUT
    if _LUT is None:
        c = np.arange(256, dtype=np.float64) / 255.0
        _LUT = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _LUT[img_u8]


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def extend_color(F: np.ndarray, w: np.ndarray, sigma: float, fallback: np.ndarray) -> np.ndarray:
    """Fill low-confidence pixels of colour F from confident neighbours (normalised convolution)."""
    num = cv2.GaussianBlur(F * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    ext = np.where(den > 1e-4, num / np.maximum(den, 1e-4), fallback)
    return (w[..., None] * F + (1 - w[..., None]) * ext).astype(np.float32)


def subject_color(img_lin: np.ndarray, alpha: np.ndarray, clean_lin: np.ndarray | None, ext_px: float = 6.0
                  ) -> np.ndarray:
    """Foreground colour F (straight, not premultiplied) defined on and around the subject."""
    a = alpha[..., None]
    if clean_lin is None:
        Fu = img_lin
    else:
        Fu = np.clip((img_lin - (1.0 - a) * clean_lin) / np.maximum(a, 1e-3), 0.0, 1.0)
        Fu = np.where(a > 0.02, Fu, img_lin)
    w = np.clip((alpha - 0.3) / 0.4, 0.0, 1.0).astype(np.float32)   # trust only well-covered pixels
    return extend_color(Fu.astype(np.float32), w, max(ext_px, 1.0), img_lin)


def premultiply(img_lin: np.ndarray, alpha: np.ndarray, clean_lin: np.ndarray | None) -> np.ndarray:
    """Premultiplied subject colour alpha*F. With a clean plate: I - (1-alpha)*G, clipped to the
    physically valid range [0, alpha] (F <= 1); exact wherever the plate explains the edge."""
    a = alpha[..., None]
    if clean_lin is None:
        return (img_lin * a).astype(np.float32)
    return np.clip(img_lin - (1.0 - a) * clean_lin, 0.0, np.minimum(a, img_lin)).astype(np.float32)


def soften_validity(v: np.ndarray, px: float = 2.0) -> np.ndarray:
    """Continuous source-domain validity: 1 deep inside, ramping to 0 at the domain edge."""
    if v.max() <= 0 or v.min() >= 1:
        return v.astype(np.float32)
    return (v * cv2.GaussianBlur(v.astype(np.float32), (0, 0), px)).astype(np.float32)


def blend_layers(Qa, ma, va, Qb, mb, vb, c: float):
    """Texture blend of two warped premultiplied layers. ``v*`` = (soft) source-domain validity.
    Where one layer has no real pixels the other one gradually takes over its weight; the
    weights are continuous in c and v (no pop when a pixel becomes valid)."""
    va = va.astype(np.float32)
    vb = vb.astype(np.float32)
    na = (1.0 - c) * va + c * va * (1.0 - vb)
    nb = c * vb + (1.0 - c) * vb * (1.0 - va)
    Q = na[..., None] * Qa + nb[..., None] * Qb
    m = na * ma + nb * mb
    return Q.astype(np.float32), np.clip(m, 0.0, 1.0).astype(np.float32)


def feather_layer(Q: np.ndarray, m: np.ndarray, sigma: float, ext_px: float = 6.0):
    """Feather the final coverage once (Gaussian, sigma px) and re-premultiply with the
    layer's own colour extended outward (so the widened edge has subject colour, not black)."""
    if sigma < 0.3:
        return Q, m
    F = Q / np.maximum(m, 1e-4)[..., None]
    w = np.clip((m - 0.3) / 0.4, 0.0, 1.0).astype(np.float32)
    F = extend_color(np.clip(F, 0, 1).astype(np.float32), w, max(ext_px, 2 * sigma), np.zeros_like(Q))
    mf = cv2.GaussianBlur(m, (0, 0), sigma)
    return (mf[..., None] * F).astype(np.float32), mf.astype(np.float32)


def composite(Q: np.ndarray, m: np.ndarray, G: np.ndarray) -> np.ndarray:
    return Q + (1.0 - m)[..., None] * G
