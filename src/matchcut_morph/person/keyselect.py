"""Score face matches near the cut before running pose and segmentation."""
from dataclasses import dataclass, replace
from math import hypot, log, sqrt

import cv2
import numpy as np

from .. import media
from . import analysis, sources
from .keyframes import SourceGeometry


@dataclass(frozen=True)
class Candidate:
    frame: int
    pitch: float
    yaw: float
    size: float  # square root of face box area in design pixels
    sharpness: float
    trim: float  # seconds discarded from this side


@dataclass(frozen=True)
class PairScore:
    a: Candidate
    b: Candidate
    pose: float
    scale: float
    blur: float
    boundary: float

    @property
    def total(self):
        return self.pose + self.scale + self.blur + self.boundary


def rank_pairs(users: list[Candidate], films: list[Candidate]) -> list[PairScore]:
    """Lower is better. Compare sharpness within each clip to allow for different optics."""
    sharp_a = max(c.sharpness for c in users)
    sharp_b = max(c.sharpness for c in films)
    scores = []
    for a in users:
        for b in films:
            pose = hypot(a.yaw - b.yaw, a.pitch - b.pitch) / 30
            scale = abs(log(b.size / a.size))
            blur = 0.25 * (log((1 + sharp_a) / (1 + a.sharpness))
                           + log((1 + sharp_b) / (1 + b.sharpness)))
            # A cut must save at least 7.5 degrees of pose error (or equivalent)
            # to justify trimming, with an additional cost per second lost.
            trim = a.trim + b.trim
            boundary = 0.25 + 0.5 * trim if trim else 0.0
            scores.append(PairScore(a, b, pose, scale, blur, boundary))
    return sorted(scores, key=lambda pair: pair.total)


def _candidates(side, path, geom, fps, flip_b=False):
    boundary = geom.user_key_frame if side == "A" else geom.film_key_frame
    window = max(0, round(fps) - 1)
    if side == "A":
        first, last = max(1, boundary - window), boundary
    else:
        first, last = boundary, min(geom.film_last_frame, boundary + window)
    candidates = []
    for i, image in enumerate(sources.side_frames(side, path, first, last), first):
        if (i - boundary) % 3:
            continue
        if side == "B":
            image = analysis.film_design_frame(image, geom, flip_b)
        try:
            face = analysis.candidate_face(image, side, i)
        except analysis.AnalysisError:
            continue  # A missed detection only disqualifies this candidate.
        w, h = face.bbox[2:4] - face.bbox[:2]
        pitch, yaw = map(float, face.pose[:2])
        height, width = image.shape[:2]
        x0, y0, x1, y1 = np.clip(np.rint(face.bbox[:4]), 0, [width, height] * 2).astype(int)
        if x1 <= x0 or y1 <= y0 or not np.isfinite([pitch, yaw, w, h]).all():
            continue
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        candidates.append(Candidate(i, pitch, yaw, sqrt(float(w) * h), sharpness, abs(i - boundary) / fps))
    if not candidates:
        raise analysis.AnalysisError(f"Side {side}, frame {boundary}: no face detected in frames {first}..{last}")
    return candidates


def select_keyframes(video_a, video_b, geom: SourceGeometry, *, flip_b=False):
    """Return updated one-based native frame numbers and the two best matches."""
    try:
        users = _candidates("A", video_a, geom, geom.user_fps)
    except media.MediaError as exc:
        raise media.MediaError(f"Side A, frame {geom.user_key_frame} search: {exc}") from exc
    try:
        fps = media.probe(video_b).fps
    except media.MediaError as exc:
        raise media.MediaError(f"Side B, frame {geom.film_key_frame}: {exc}") from exc
    films = _candidates("B", video_b, geom, fps, flip_b)
    scores = rank_pairs(users, films)
    best = scores[0]
    return replace(geom, user_key_frame=best.a.frame, film_key_frame=best.b.frame), scores[:2]
