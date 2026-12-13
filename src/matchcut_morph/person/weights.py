"""Quarter-resolution head, reveal and background compositing weights."""
import cv2
import numpy as np

from .config import PersonEdit
from .flowinterp import ramp
from .geometry import SamplingMaps
from .keyframes import KeyAnalysis, SourceGeometry


def validity(x, y, dw, dh, margin, feather):
    distance = np.minimum(np.minimum(x + margin, dw + margin - x), np.minimum(y, dh - y))
    z = np.clip(distance / feather + 1, 0, 1)
    return z * z * (3 - 2 * z)


def _sample(mask, x, y):
    return cv2.remap(mask, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class Weights:
    def __init__(self, analysis: KeyAnalysis, edit: PersonEdit, geom: SourceGeometry, margin: float):
        self.analysis = analysis
        self.edit = edit
        self.dw, self.dh = geom.design_w, geom.design_h
        self.margin = margin
        self.diag = np.hypot(self.dw, self.dh)
        qw, qh = edit.res[0] // 4, edit.res[1] // 4
        self.yy, self.xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
        rng = np.random.default_rng(edit.seed)
        noise = rng.standard_normal((qh, qw)).astype(np.float32)
        self.noise = cv2.GaussianBlur(noise, (0, 0), 55 * qw / self.dw)
        self.noise /= np.abs(self.noise).max() + 1e-6
        diameter = max(3, int(edit.head_grow * qw) | 1)
        self.dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        clothes = np.clip(analysis.m.person - analysis.m.headneck, 0, 1)
        self.body = cv2.erode(clothes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    def at(self, t, maps: SamplingMaps, center):
        edit = self.edit
        u, m = self.analysis.u, self.analysis.m
        qw = self.xx.shape[1]
        ux, uy, p1x, p1y, ptx, pty = maps
        valid = validity(ptx, pty, self.dw, self.dh, self.margin, edit.valid_feather)
        hu, hm = _sample(u.headneck, ux, uy), _sample(m.headneck, p1x, p1y)
        pu, pm = _sample(u.person, ux, uy), _sample(m.person, p1x, p1y)
        head = cv2.GaussianBlur(cv2.dilate(np.maximum(hu, hm), self.dil), (0, 0), 0.012 * qw)
        body = cv2.GaussianBlur(_sample(self.body, p1x, p1y), (0, 0), 0.006 * qw)
        wh = ramp(t, edit.head) * np.clip(head, 0, 1) * (1 - edit.excl_body * np.clip(body, 0, 1))

        person = cv2.GaussianBlur(np.maximum(pu, pm), (0, 0), 0.015 * qw)
        hc = center * qw / self.dw
        d = (np.hypot(self.xx - hc[0], self.yy - hc[1]) * (self.dw / qw) / self.diag
             + self.noise * edit.noise_amp - edit.body_pri * person)
        dmin, dmax = float(d.min()), float(d.max())
        front = dmin - edit.soft + ramp(t, edit.reveal) * (dmax - dmin + 2 * edit.soft)
        z = np.clip((front - d) / edit.soft, 0, 1)
        wr = z * z * (3 - 2 * z)
        if edit.bg_mode == "global":
            wq = np.maximum(np.maximum(wh, wr * np.clip(person, 0, 1)), ramp(t, edit.bg)) * valid
        else:
            wq = np.maximum(wh, wr) * valid
        return wq, person


def background_defocus(t, edit: PersonEdit):
    """Defocus envelope; unset intervals preserve the reference triangular profile."""
    if edit.bg_blur_in is not None:
        return ramp(t, edit.bg_blur_in) * (1 - ramp(t, edit.bg_blur_out))
    b0, b1 = edit.bg
    pad = 0.12 * (b1 - b0)
    mid = (b0 + b1) / 2
    return ramp(t, (b0 - pad, mid)) * (1 - ramp(t, (mid, b1 + pad)))


def masked_blur(layer, background, sigma, *, fallback=None):
    """Normalise by the background support in each Gaussian footprint."""
    support = cv2.GaussianBlur(background, (0, 0), sigma)
    colors = cv2.GaussianBlur(layer * background[..., None], (0, 0), sigma)
    result = colors / np.maximum(support[..., None], 1e-6)
    if fallback is not None:
        missing = support < 1e-6
        result[missing] = fallback[missing]
    return result


def blur_background(iu, im, person, t, edit: PersonEdit):
    if edit.bg_mode != "global" or edit.bg_blur <= 0:
        return iu, im
    bt = background_defocus(t, edit)
    if bt <= 0.01:
        return iu, im
    sigma = edit.bg_blur * bt
    bg = cv2.resize(1 - np.clip(person * 1.3, 0, 1), edit.res, interpolation=cv2.INTER_LINEAR)[..., None]
    if edit.align == "subject":
        def masked(layer):
            return layer * (1 - bg) + masked_blur(layer, bg[..., 0], sigma) * bg

        return masked(iu), masked(im)

    def defocus(layer):
        return layer * (1 - bg) + cv2.GaussianBlur(layer, (0, 0), sigma) * bg

    return defocus(iu), defocus(im)
