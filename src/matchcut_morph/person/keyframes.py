"""Shared data model of the person pipeline: key-frame analysis results and source geometry.

The analysis of one key frame (``SideAnalysis``) is everything the renderer needs from the face /
pose / segmentation models, in design coordinates (1280x720). ``load_fixtures`` reads the reference
fixtures (``reference/fixtures``); ``person.analysis`` produces the same structure from the videos.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

MASK_NAMES = ("head", "headneck", "person")
SIDES = ("u", "m")  # u = clip A (user, cut away from), m = clip B (movie, cut into)


@dataclass(frozen=True)
class SourceGeometry:
    """Source crops and cadence; defaults retain the frame-exact reference geometry."""
    design_w: int = 1280
    design_h: int = 720
    user_key_frame: int = 235          # 1-based frame of A used as key frame (A's last frame)
    user_fps: float = 30.0
    film_key_frame: int = 1            # 1-based native (60p) frame of B used as key frame
    film_fps_unique: float = 24.0      # cadence of B's unique frames
    film_rows: tuple[int, int] = (60, 1230)       # active picture rows of B (2.39:1)
    film_cols_169: tuple[int, int] = (200, 2280)  # 16:9 area of B (width 2080)
    film_cols_src: tuple[int, int] = (5, 2475)    # columns kept for rendering (195 px margin each side)
    film_cols_active: tuple[int, int] | None = None  # detected picture columns (UI excluded); subject canvas
    film_last_frame: int = 341         # last native frame of B used in the cut
    pulldown_scan: int = 79            # native frames scanned for unique-frame detection
    pulldown_thresh: float = 0.3       # mean abs grey difference (260x146) that starts a new unique frame
    user_rows: tuple[int, int] | None = None
    user_cols_169: tuple[int, int] | None = None
    user_fps_native: float = 30.0
    film_fps_native: float = 60.0      # media.probe native average (59.98 on reference), unsnapped
    pulldown: bool = True
    film_uniq: tuple[int, ...] = ()
    detection_notes: tuple[str, ...] = ()

    @classmethod
    def detect(cls, video_a, video_b, res=(1920, 1080)) -> SourceGeometry:
        from .detect import detect_source_geometry
        return detect_source_geometry(video_a, video_b, res)

    def to_dict(self) -> dict:
        """JSON-serializable source diagnostics, including measured and effective rates."""
        return asdict(self)

    def user_design(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Normalize A once; a clean design-size frame passes through without copying."""
        rows = slice(*self.user_rows) if self.user_rows is not None else slice(None)
        cols = slice(*self.user_cols_169) if self.user_cols_169 is not None else slice(None)
        picture = frame_bgr[rows, cols]
        if picture.shape[:2] == (self.design_h, self.design_w):
            return picture
        return cv2.resize(picture, (self.design_w, self.design_h), interpolation=cv2.INTER_AREA)

    def film_key_design(self, frame_bgr: np.ndarray) -> np.ndarray:
        """B's native frame -> its 16:9 area resized to design size (INTER_AREA), as used for analysis."""
        r0, r1 = self.film_rows
        c0, c1 = self.film_cols_169
        return cv2.resize(frame_bgr[r0:r1, c0:c1], (self.design_w, self.design_h), interpolation=cv2.INTER_AREA)


@dataclass
class SideAnalysis:
    """Analysis of one key frame, design coordinates (x right, y down, pixel centres at integers)."""
    bbox: np.ndarray        # (4,) float64 face box x0, y0, x1, y1 (insightface detection)
    lmk106: np.ndarray      # (106, 2) float64 insightface 2d106 landmarks
    shoulders: np.ndarray   # (2, 2) float64 MediaPipe pose landmarks 11 and 12 (x, y)
    head: np.ndarray        # (H, W) float32 0..1 hair + face skin
    headneck: np.ndarray    # (H, W) float32 0..1 hair + face skin + body skin
    person: np.ndarray      # (H, W) float32 0..1 1 - background
    extra: dict | None = None   # optional raw model outputs (kps, lmk68, pose, pose_kp ...) for reports


@dataclass
class KeyAnalysis:
    u: SideAnalysis
    m: SideAnalysis

    def side(self, key: str) -> SideAnalysis:
        return {"u": self.u, "m": self.m}[key]


def quantize_mask(m: np.ndarray) -> np.ndarray:
    """Round-trip a 0..1 mask through 8-bit PNG precision, exactly as the fixtures were stored."""
    return np.clip(np.asarray(m, np.float32) * 255, 0, 255).astype(np.uint8).astype(np.float32) / 255


def read_mask(path: str | Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"cannot read mask {path}")
    return m.astype(np.float32) / 255


def side_from_align_pts(entry: dict, masks: dict[str, np.ndarray]) -> SideAnalysis:
    kp = entry["pose_kp"]
    return SideAnalysis(
        bbox=np.asarray(entry["bbox"], np.float64)[:4],
        lmk106=np.asarray(entry["lmk106"], np.float64),
        shoulders=np.array([kp[11][:2], kp[12][:2]], np.float64),
        head=masks["head"], headneck=masks["headneck"], person=masks["person"],
        extra={k: v for k, v in entry.items() if k not in ("bbox", "lmk106")},
    )


def load_fixtures(align_pts: str | Path, seg_dir: str | Path) -> KeyAnalysis:
    """Read ``align_pts.json`` + ``seg/{u,m}_{head,headneck,person}.png`` (reference fixture format)."""
    with open(align_pts, encoding="utf-8") as f:
        P = json.load(f)
    sides = {}
    for key in SIDES:
        masks = {name: read_mask(Path(seg_dir) / f"{key}_{name}.png") for name in MASK_NAMES}
        sides[key] = side_from_align_pts(P[key], masks)
    return KeyAnalysis(**sides)


def save_fixtures(ka: KeyAnalysis, align_pts: str | Path, seg_dir: str | Path) -> None:
    """Write a KeyAnalysis in the fixture format (inverse of ``load_fixtures`` up to 8-bit mask precision)."""
    Path(seg_dir).mkdir(parents=True, exist_ok=True)
    Path(align_pts).parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in SIDES:
        sa = ka.side(key)
        entry = {k: v for k, v in (sa.extra or {}).items()}
        entry["bbox"] = np.asarray(sa.bbox, float).tolist()
        entry["lmk106"] = np.asarray(sa.lmk106, float).tolist()
        if "pose_kp" not in entry:  # minimal pose list with the two shoulders at 11 / 12
            kp = [[0.0, 0.0, 0.0] for _ in range(33)]
            kp[11] = [*map(float, sa.shoulders[0]), 1.0]
            kp[12] = [*map(float, sa.shoulders[1]), 1.0]
            entry["pose_kp"] = kp
        out[key] = entry
        for name in MASK_NAMES:
            m = getattr(sa, name)
            cv2.imwrite(str(Path(seg_dir) / f"{key}_{name}.png"), np.clip(m * 255, 0, 255).astype(np.uint8))
    with open(align_pts, "w", encoding="utf-8") as f:
        json.dump(out, f)
