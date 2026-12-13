"""Face-free similarity alignment and per-frame subject compositing."""
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

from . import analysis, sources
from .flowinterp import ramp
from .weights import blur_background, masked_blur


def _affine(scale, translation):
    x, y = translation
    return np.float32([[scale, 0, x], [0, scale, y]])


@dataclass(frozen=True)
class Similarity:
    scale: float
    translation: np.ndarray  # A -> full B canvas, in output pixels
    center: np.ndarray       # A mask centroid
    iou: float

    def cameras(self, e, pad):
        """Move both centres to the same point, landing B on its detected crop."""
        target = self.scale * self.center + self.translation
        point = self.center + e * (target - [pad, 0] - self.center)
        sa, sb = self.scale ** e, self.scale ** (e - 1)
        return _affine(sa, point - sa * self.center), _affine(sb, point - sb * target)


def fit_similarity(mask_a, mask_b) -> Similarity:
    """Maximise quarter-resolution IoU within 30 pixels of centroid alignment."""
    def quarter(mask, side):
        small = (mask[::4, ::4] > 0).astype(np.float32)
        y, x = np.nonzero(small)
        if not len(x):
            raise analysis.AnalysisError(f"Side {side}: no segmented subject for alignment")
        return small, np.array([x.mean(), y.mean()])

    a, ca = quarter(mask_a, "A")
    b, cb = quarter(mask_b, "B")
    h, w = b.shape
    area_b = b.sum()
    radius = 30

    def evaluate(scale):
        origin = cb - scale * ca + radius
        # Warp once per scale. Sliding B across the padded result evaluates
        # every integer offset, including the prototype's three-pixel grid.
        warped = cv2.warpAffine(a, _affine(scale, origin), (w + 2 * radius, h + 2 * radius))
        # B is binary, so correlation equals sum(min(warped, B)). Account
        # for clipping at each edge when computing the union.
        inter = cv2.matchTemplate(warped, b, cv2.TM_CCORR)
        integral = cv2.integral(warped)
        area = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
        iou = inter / (area + area_b - inter)
        y, x = np.unravel_index(iou.argmax(), iou.shape)
        score = min(1., float(iou[y, x]))
        return Similarity(scale, (origin - [x, y]) * 4, ca * 4, score)

    # Search a factor of two either side of the area-derived estimate.
    # Log spacing gives small and large subjects the same relative precision.
    estimate = float(np.sqrt(area_b / a.sum()))
    step = 2 ** (1 / 24)
    coarse = max((evaluate(estimate * step ** k) for k in range(-24, 25)), key=lambda fit: fit.iou)
    return max((evaluate(coarse.scale * step ** (k / 10)) for k in range(-10, 11)),
               key=lambda fit: fit.iou)


def _film_view(image, matrix):
    """Avoid stretching antialiased letterbox edges across the exposed border."""
    height = image.shape[0]
    depth = max(1, round(height * .005))
    scale, offset = matrix[1, 1:]

    def faded(edge):
        return edge[0].mean() < .65 * edge[depth].mean()

    top = depth if offset > 0 and faded(image) else 0
    bottom = height
    if scale * (height - 1) + offset < height - 1 and faded(image[::-1]):
        bottom -= depth
    # Keep the original pixel coordinates and the full crop at camera rest.
    adjusted = matrix.copy()
    adjusted[1, 2] += top * scale
    return slice(top, bottom), adjusted


def layers(video_a, film, edit, geom, timing, meta):
    """Sample the speed ramps at source-frame precision, sharing masks on holds."""
    ow, oh = edit.res
    quarter = (ow // 4, oh // 4)
    first = timing.user_last + 1
    user = {
        i: cv2.resize(frame, edit.res, interpolation=cv2.INTER_LANCZOS4)
        for i, frame in enumerate(sources.side_frames("A", video_a, first, geom.user_key_frame), first)
    }

    @cache
    def masks(side, index):
        return analysis.subject_masks(user[index] if side == "A" else film[index])

    a_indices = np.rint(timing.tau * geom.user_fps).astype(int) + 1
    b_indices = np.rint(timing.Tf * geom.film_fps_unique).astype(int)
    mid = round(sum(edit.head) / 2 * (edit.n - 1))
    j = int(b_indices[np.clip(mid, 0, edit.n - 1)])
    ah, ap = masks("A", geom.user_key_frame)
    bh, bp = masks("B", j)
    # Less than 0.1% of the output is too little hair to constrain scale.
    hair = min(cv2.countNonZero(ah), cv2.countNonZero(bh)) >= .001 * ow * oh
    fit = fit_similarity(ah, bh) if hair else fit_similarity(ap, bp)
    if fit.iou < .5:
        meta["warnings"].append(
            f"Poor subject alignment (IoU {fit.iou:.3f} below 0.5). Check the overlap at the switch.")
    meta.update(
        alignment_mask="hair" if hair else "person", alignment_iou=fit.iou,
        hair_iou=fit.iou if hair else None, s=fit.scale, c=fit.center.tolist(),
        translation=(fit.translation - [film.pad_o, 0]).tolist(),
        film_alignment_frame=film.uniq[j] - 1, film_window_x=film.pad_o,
        glasses_fade=None, glasses_detected=False, glasses_mask_pixels=0,
    )
    # Include loose hair just beyond the segmentation before feathering.
    radius = max(1, round(.025 * quarter[0]))
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for t, i, j in zip(timing.ts, a_indices, b_indices):
        ma, mb = fit.cameras(ramp(t, edit.cam), film.pad_o)
        a = cv2.warpAffine(user[i], ma, edit.res, flags=cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REFLECT_101)
        rows, mb = _film_view(film[j], mb)
        b = cv2.warpAffine(film[j][rows], mb, edit.res, flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
        # A coat reaching the bottom of a frame must continue into the
        # extended pixels too, or its texture cuts off at a horizontal seam.
        pa = cv2.warpAffine(masks("A", i)[1], ma / 4, quarter, borderMode=cv2.BORDER_REFLECT_101)
        pb = cv2.warpAffine(masks("B", j)[1][rows], mb / 4, quarter, borderMode=cv2.BORDER_REPLICATE)
        union = np.maximum(pa, pb)
        feather = quarter[0] / 160
        person = cv2.GaussianBlur(union.astype(np.float32), (0, 0), feather)
        switch = cv2.GaussianBlur(cv2.dilate(union, grow).astype(np.float32), (0, 0), feather)
        bg = ramp(t, edit.bg)
        weight = np.maximum(ramp(t, edit.head) * switch, bg)
        a, b = blur_background(a.astype(np.float32), b.astype(np.float32), person, t, edit)
        if weight.max() > bg:
            # Where A's silhouette extends past B, reveal the surrounding
            # A background until the background dissolve catches up. Otherwise
            # the widened switch would draw a ring of B's background.
            film_person = cv2.GaussianBlur(pb.astype(np.float32), (0, 0), feather)
            gap = (1 - film_person) * (weight - bg) / np.maximum(weight, 1e-6)
            fill = masked_blur(cv2.resize(a, quarter, interpolation=cv2.INTER_AREA),
                               np.clip(1 - switch, 0, 1), radius, fallback=cv2.resize(b, quarter))
            b += cv2.resize(gap, edit.res)[..., None] * (cv2.resize(fill, edit.res) - b)
        yield a, b, weight
