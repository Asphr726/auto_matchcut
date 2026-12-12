"""Film background similarity transforms from unique frame zero, in design pixels."""
import cv2
import numpy as np

from .sources import FilmSource


class CameraTrack:
    def __init__(self, film: FilmSource, person: np.ndarray, res, so: float, need_j: int):
        ow, oh = res
        offset = np.array([0.5 * so - 0.5 + film.pad_o, 0.5 * so - 0.5])
        transform = np.array([[so, 0, offset[0]], [0, so, offset[1]]], np.float32)
        person = cv2.warpAffine(person, transform, (film.width, oh))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.1 * ow) | 1,) * 2)
        person = cv2.dilate((person > 0.3).astype(np.uint8), kernel)
        mask = ((1 - person) * 255).astype(np.uint8)
        orb = cv2.ORB_create(5000)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        def features(j):
            gray = cv2.cvtColor(film[j].astype(np.uint8), cv2.COLOR_BGR2GRAY)
            return orb.detectAndCompute(gray, mask)

        self.transforms = [np.eye(2, 3)]
        self.diagnostics = []
        k0, d0 = features(0)
        for j in range(1, need_j + 1):
            kj, dj = features(j)
            matches = matcher.match(d0, dj)
            if len(matches) < 2:
                raise ValueError(f"not enough background matches for film frame j={j}")
            p0 = np.float32([k0[m.queryIdx].pt for m in matches])
            pj = np.float32([kj[m.trainIdx].pt for m in matches])
            affine, inliers = cv2.estimateAffinePartial2D(
                p0, pj, method=cv2.RANSAC, ransacReprojThreshold=1.5 * so
            )
            if affine is None:
                raise ValueError(f"could not estimate camera motion for film frame j={j}")
            linear, shift = affine[:, :2], affine[:, 2]
            translation = (linear @ offset + shift - offset) / so
            self.transforms.append(np.hstack([linear, translation[:, None]]))
            self.diagnostics.append({"j": j, "inliers": int(inliers.sum()), "matches": len(matches)})

    def at(self, x: float) -> np.ndarray:
        j = int(np.floor(x + 1e-6))
        if j + 1 >= len(self.transforms):
            return self.transforms[-1]
        f = x - j
        return (1 - f) * self.transforms[j] + f * self.transforms[j + 1]
