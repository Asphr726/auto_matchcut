"""Detect thin eyeglass frames and fade them out in A's source coordinates."""

import cv2
import numpy as np

from .flowinterp import ramp


def glasses_mask(img, lmk, bbox, head):
    """Return a binary inpainting mask and the eye band searched (both uint8, 0/1)."""
    height, width = img.shape[:2]
    eyes = (lmk[33:43], lmk[87:97])
    brows = (lmk[43:52], lmk[97:106])
    brow_top = min(pts[:, 1].min() for pts in brows)
    eye_bottom = max(pts[:, 1].max() for pts in eyes)
    face_width = bbox[2] - bbox[0]
    y0 = brow_top - 0.15 * (bbox[3] - bbox[1])
    y1 = eye_bottom + 1.25 * (eye_bottom - brow_top)
    x0, x1 = bbox[0] - 0.15 * face_width, bbox[2] + 0.15 * face_width
    roi = np.zeros((height, width), np.uint8)
    roi[int(max(0, y0)):int(min(height, y1)), int(max(0, x0)):int(min(width, x1))] = 1
    roi &= cv2.dilate((head > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8))

    # Protect the eyes with a little extra padding and leave the brows intact.
    keep = np.zeros_like(roi)
    for pts in eyes:
        cv2.fillConvexPoly(keep, cv2.convexHull(pts.astype(np.int32)), 1)
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    for pts in brows:
        cv2.fillConvexPoly(keep, cv2.convexHull(pts.astype(np.int32)), 1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    lines = ((dark > 14) & (roi > 0) & (keep == 0)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    # Require at least one long rim or temple before including shorter fragments.
    valid = stats[:, cv2.CC_STAT_AREA] >= 12
    valid[0] = False  # background
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    if not np.any(valid & (extent >= 0.4 * face_width)):
        return np.zeros_like(roi), roi
    mask = valid[labels].astype(np.uint8)
    return cv2.dilate(mask, np.ones((2, 2), np.uint8)), roi


class GlassesFade:
    """Track the key-frame mask and cache the repair while A is frozen."""

    def __init__(self, key_frame, side, interval):
        self.interval = interval
        key = key_frame.astype(np.uint8)
        mask, band = glasses_mask(key, side.lmk106, side.bbox, side.head)
        self.pixels = cv2.countNonZero(mask)
        self.mask = mask * 255
        self.aligned_mask = self.mask
        self._tau = None
        if self.pixels:
            # Give the eye band some context for registration without tracking the background.
            x, y, w, h = cv2.boundingRect(band)
            self._region = np.s_[max(0, y - 15):y + h + 15, max(0, x - 15):x + w + 15]
            self._key_gray = cv2.cvtColor(key[self._region], cv2.COLOR_BGR2GRAY)

    def _align(self, image):
        gray = cv2.cvtColor(image[self._region], cv2.COLOR_BGR2GRAY)
        if np.array_equal(gray, self._key_gray):
            return self.mask
        try:
            _, transform = cv2.findTransformECC(
                self._key_gray, gray, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5),
            )
        except cv2.error:  # ECC did not converge.
            return self.mask
        # ECC maps key to current coordinates relative to the crop origin.
        rows, cols = self._region
        origin = np.array([cols.start, rows.start], np.float32)
        transform[:, 2] += origin - transform[:, :2] @ origin
        coverage = cv2.warpAffine(self.mask, transform, self.mask.shape[::-1], flags=cv2.INTER_LINEAR)
        # Include quarter-covered pixels so subpixel motion doesn't break thin rims.
        return cv2.threshold(coverage, 63, 255, cv2.THRESH_BINARY)[1]

    def apply(self, frame, tau, t):
        g = ramp(t, self.interval)
        if not self.pixels or g <= 1e-3:
            return frame
        if tau != self._tau:
            image = np.clip(frame + 0.5, 0, 255).astype(np.uint8)
            self.aligned_mask = self._align(image)
            clean = cv2.inpaint(image, self.aligned_mask, 4, cv2.INPAINT_TELEA)
            self._indices = np.nonzero(self.aligned_mask)
            self._clean = clean[self._indices].astype(np.float32)
            self._tau = tau
        # Keep the original float samples everywhere outside the repaired lines.
        result = frame.copy()
        result[self._indices] = frame[self._indices] * (1 - g) + self._clean * g
        return result
