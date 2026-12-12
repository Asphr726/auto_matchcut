"""Reference sharpening and partial Reinhard transfer in float Lab."""
from typing import NamedTuple

import cv2
import numpy as np


class LabStats(NamedTuple):
    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def to_lab(img):
    return cv2.cvtColor(np.clip(img / 255, 0, 1).astype(np.float32), cv2.COLOR_BGR2LAB)


def stats(img) -> LabStats:
    lab = to_lab(img).reshape(-1, 3)
    return LabStats(lab.mean(0), lab.std(0))


def transfer(img, src: LabStats, dst: LabStats, amt: float):
    if amt <= 1e-3:
        return img
    lab = to_lab(img)
    ratio = np.clip(dst.std / src.std, [0.7, 0.9, 0.9], [1.4, 1.1, 1.1])
    lab = lab * (1 - amt) + ((lab - src.mean) * ratio + dst.mean) * amt
    return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255


def sharpen(img, amount, e, so, s):
    if amount > 0 and e > 0.02:
        blurred = cv2.GaussianBlur(img, (0, 0), 1.2 * so * s ** e / 1.5)
        return img + amount * e * (img - blurred)
    return img
