"""Validated typed configuration for the morph renderer.

Inputs that are *given* (not detected): two subject-matched videos, B's anchor time,
and one subject mask per clip at its anchor frame. A's anchor defaults to A's last
frame (A is cut from its end). Unknown keys are rejected so typos never silently
fall back to defaults.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .easing import Curve


class ConfigError(ValueError):
    pass


PRESETS: dict[str, dict] = {
    # similar static objects: long, soft shape/texture morph, short central background dissolve
    "silky": {"morph_duration_s": 0.8, "background_mode": "short_dissolve",
              "shape_curve": {"start": 0.0, "end": 0.8}, "texture_curve": {"start": 0.15, "end": 0.85},
              "background_curve": {"start": 0.42, "end": 0.72}},
    # fast montage: short morph, background snaps (optionally on a beat)
    "rhythmic": {"morph_duration_s": 0.4, "background_mode": "snap",
                 "shape_curve": {"start": 0.0, "end": 0.85}, "texture_curve": {"start": 0.1, "end": 0.8}},
    # apertures / round objects: the new world spreads out of the morphing object
    "portal": {"morph_duration_s": 0.8, "background_mode": "object_reveal",
               "reveal_curve": {"start": 0.25, "end": 0.9}},
    # strong scale match: the same morph with a constrained camera push through the cut
    "zoom_morph": {"morph_duration_s": 0.8, "background_mode": "short_dissolve", "push_through": 1.15,
                   "release_duration_s": 0.7},
}

BACKGROUND_MODES = ("short_dissolve", "snap", "object_reveal")
WARPS = ("piecewise_affine", "tps")


@dataclass
class MorphEdit:
    preset: str = "silky"
    transition: str = "object_morph"   # only the object morph is implemented here
    morph_duration_s: float = 0.8
    pre_a_s: float | None = None       # pure A before the overlap (s); None = all of A from its first frame
    post_b_s: float | None = None      # pure B after the overlap (s); None = all of B to its last frame
    overlap_anchor_fraction: float = 1.0  # r: both anchors at normalised time r (1 = last morph frame; A ends at its anchor)
    rate_a: float = 1.0
    rate_b: float = 1.0
    min_overlap_s: float = 0.2         # shorter than this -> aligned hard cut
    foreground_warp: str = "piecewise_affine"
    background_mode: str = "short_dissolve"
    shape_curve: Curve = field(default_factory=lambda: Curve(0.0, 0.8))
    texture_curve: Curve = field(default_factory=lambda: Curve(0.15, 0.85))
    background_curve: Curve = field(default_factory=lambda: Curve(0.42, 0.72))
    reveal_curve: Curve = field(default_factory=lambda: Curve(0.3, 0.9))
    snap_fraction: float = 0.5
    snap_soften_frames: int = 2
    reveal_edge_frac: float = 0.05     # soft reveal boundary width, fraction of canvas diagonal
    contour_samples: int = 64
    interior_rings: list[float] = field(default_factory=lambda: [0.4, 0.75])
    feather_px_at_1080p: float = 4.0
    outer_ring_px_at_1080p: float = 10.0  # landmark ring just outside the silhouette (carries the soft edge)
    release_duration_s: float = 0.4
    max_scale: float = 1.6             # max zoom of B (subject size match); B is never shrunk below cover
    max_push_in: float = 1.25          # max zoom of A's end when B's subject is larger than A's
    push_in_s: float = 0.75
    push_through: float = 1.0          # optional shared camera push through the morph (zoom_morph preset)
    rotation_align: bool = False       # only for elongated subjects with reliable principal axes
    max_rot_deg: float = 10.0
    mask_propagation: str = "track"    # track (classical) | sam2 (optional model, see backend.py)
    plate_window_s: float = 1.0        # extra frames on each side used for clean-plate reconstruction
    output_fps: float | None = None    # default: A's native frame rate (no duplicated frames)
    output_width: int | None = None    # default: A's display size
    output_height: int | None = None
    crf: int = 17
    audio_mode: str = "crossfade"      # crossfade (A's sound into B's over the morph) | mute
    endpoint_guard: float = 0.06       # u-width of the endpoint blend that only removes numerical residue
    feather_ramp: float = 0.15         # u-width over which the edge feather grows from 0 (endpoints stay exact)
    plate_margin_px_at_1080p: float = 8.0  # clean plate replaces only the subject support + this margin
    # fallback thresholds (configurable, calibrated on synthetic footage only)
    max_invalid_frames: int = 0        # frames with folded/degenerate triangles tolerated
    max_visible_hole_frac: float = 0.25  # visible inpainted area / subject area
    min_track_confidence: float = 0.35
    max_shape_residual: float = 0.45   # contour mismatch after correspondence (normalised units)
    min_main_component: float = 0.85
    max_hole_fraction: float = 0.15
    min_mesh_coverage: float = 0.99    # fraction of the subject mask that the fixed mesh must cover
    max_mask_disagreement: float = 0.3  # external (sequence/SAM 2) mask vs tracked mask: 1 - IoU above this -> rejected
    face_landmarks: str = "off"        # off | auto: add eye/nose/mouth correspondences (optional MediaPipe, see backend.py)
    detect_overlays: bool = True       # burned-in subtitles / logos: keep screen-fixed, never morph them
    min_fragment_frac: float = 0.05     # mask components smaller than this x main subject are dropped


@dataclass
class PairLandmarks:
    a: list[list[float]] = field(default_factory=list)  # normalised source coords at A's anchor, ordered by identity
    b: list[list[float]] = field(default_factory=list)


@dataclass
class MorphConfig:
    video_a: str
    video_b: str
    anchor_time_b_s: float | None = None   # B's matched time (s); or give anchor_frame_b
    pair_id: str = ""
    anchor_time_a_s: float | None = None   # None -> A's last frame
    anchor_frame_b: int | None = None      # B's matched frame, 0-based index at B's own frame rate
    anchor_frame_a: int | None = None      # same for A (default: A's last frame)
    mask_a: str | None = None              # subject mask at A's anchor frame
    mask_b: str | None = None              # subject mask at B's anchor frame
    mask_sequence_a: str | None = None     # optional per-frame masks (npz with masks+frame_indices, or PNG dir)
    mask_sequence_b: str | None = None
    landmarks: PairLandmarks = field(default_factory=PairLandmarks)
    match_type: str = "shape"
    anchor_a: dict | None = None           # bbox hints; accepted but unused (masks are given)
    anchor_b: dict | None = None
    edit: MorphEdit = field(default_factory=MorphEdit)

    def to_dict(self):
        return asdict(self)


CURVE_KEYS = ("shape_curve", "texture_curve", "background_curve", "reveal_curve")


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", Path(s).stem, flags=re.UNICODE).strip("_")
    return s[:40] or "clip"


def _num(v, name, lo=None, hi=None, integer=False, allow_none=False, strict_lo=False):
    if v is None and allow_none:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"{name} must be a finite number (got {v!r})")
    if integer and int(v) != v:
        raise ConfigError(f"{name} must be an integer (got {v!r})")
    if lo is not None and (v < lo or (strict_lo and v <= lo)):
        raise ConfigError(f"{name} must be {'>' if strict_lo else '>='} {lo} (got {v})")
    if hi is not None and v > hi:
        raise ConfigError(f"{name} must be <= {hi} (got {v})")


def _resolve(p, base_dir):
    if p is None:
        return None
    if not isinstance(p, str):
        raise ConfigError(f"paths must be strings (got {p!r})")
    if base_dir and not os.path.isabs(p) and not os.path.exists(p):
        p = os.path.join(base_dir, p)
    return p


def edit_from_dict(ed: dict) -> MorphEdit:
    ed = dict(ed or {})
    preset = ed.get("preset", "silky")
    if preset not in PRESETS:
        raise ConfigError(f"edit.preset must be one of {sorted(PRESETS)} (got {preset!r})")
    merged = {**json.loads(json.dumps(PRESETS[preset])), **ed}
    merged["preset"] = preset
    known = {f.name for f in fields(MorphEdit)}
    bad = set(merged) - known
    if bad:
        raise ConfigError(f"unknown edit fields: {sorted(bad)}")
    for k in CURVE_KEYS:
        if k in merged:
            c = merged[k]
            if isinstance(c, Curve):
                continue
            if not isinstance(c, dict) or set(c) - {"start", "end", "easing"}:
                raise ConfigError(f"edit.{k} must be an object with start/end/easing")
            base = getattr(MorphEdit(), k)
            merged[k] = Curve(c.get("start", base.start), c.get("end", base.end), c.get("easing", base.easing))
    return MorphEdit(**merged)


def from_dict(d: dict, base_dir: str | None = None, check_files: bool = True) -> MorphConfig:
    d = dict(d)
    for k in ("video_a", "video_b"):
        if k not in d or d[k] is None:
            raise ConfigError(f"missing required field {k}")
    if d.get("anchor_time_b_s") is None and d.get("anchor_frame_b") is None:
        raise ConfigError("missing required field anchor_time_b_s (or anchor_frame_b)")
    for k in ("video_a", "video_b", "mask_a", "mask_b", "mask_sequence_a", "mask_sequence_b"):
        if k in d:
            d[k] = _resolve(d[k], base_dir)
    ed = d.pop("edit", {}) or {}
    if not isinstance(ed, dict):
        raise ConfigError("edit must be an object")
    edit = edit_from_dict(ed)
    lm = d.pop("landmarks", None) or {}
    if not isinstance(lm, dict) or set(lm) - {"a", "b"}:
        raise ConfigError("landmarks must be an object {'a': [[x,y],...], 'b': [[x,y],...]}")
    lms = PairLandmarks(a=lm.get("a", []) or [], b=lm.get("b", []) or [])
    known = {f.name for f in fields(MorphConfig)}
    unknown = set(d) - known
    if unknown:
        raise ConfigError(f"unknown config fields: {sorted(unknown)}")
    cfg = MorphConfig(**d, landmarks=lms, edit=edit)
    if not cfg.pair_id:
        cfg.pair_id = f"{_slug(cfg.video_a)}__morph__{_slug(cfg.video_b)}"
    validate(cfg, check_files=check_files)
    return cfg


def load(path: str) -> MorphConfig:
    if not os.path.isfile(path):
        raise ConfigError(f"config not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"invalid JSON in {path}: {e}") from e
    if not isinstance(d, dict):
        raise ConfigError("config must be a JSON object")
    return from_dict(d, base_dir=str(Path(path).resolve().parent))


def validate(cfg: MorphConfig, check_files: bool = True):
    e = cfg.edit
    _num(e.morph_duration_s, "edit.morph_duration_s", 0, 4.0, strict_lo=True)
    for k in ("pre_a_s", "post_b_s"):
        _num(getattr(e, k), f"edit.{k}", 0, allow_none=True)
    for k in ("release_duration_s", "push_in_s", "plate_window_s", "min_overlap_s"):
        _num(getattr(e, k), f"edit.{k}", 0)
    _num(e.overlap_anchor_fraction, "edit.overlap_anchor_fraction", 0, 1)
    for k in ("rate_a", "rate_b"):
        _num(getattr(e, k), f"edit.{k}", 0.85, 1.2)
    if e.transition != "object_morph":
        raise ConfigError("edit.transition: only 'object_morph' is implemented by the morph renderer")
    for k in ("anchor_a", "anchor_b"):
        v = getattr(cfg, k)
        if v is not None and not isinstance(v, dict):
            raise ConfigError(f"{k} must be an object (bbox hint) or null")
    if e.foreground_warp not in WARPS:
        raise ConfigError(f"edit.foreground_warp must be one of {WARPS}")
    if e.background_mode not in BACKGROUND_MODES:
        raise ConfigError(f"edit.background_mode must be one of {BACKGROUND_MODES}")
    for k in CURVE_KEYS:
        getattr(e, k).validate(f"edit.{k}")
    _num(e.snap_fraction, "edit.snap_fraction", 0, 1)
    _num(e.snap_soften_frames, "edit.snap_soften_frames", 0, 12, integer=True)
    _num(e.reveal_edge_frac, "edit.reveal_edge_frac", 0.0, 0.5, strict_lo=True)
    _num(e.contour_samples, "edit.contour_samples", 16, 256, integer=True)
    if not isinstance(e.interior_rings, list) or not all(
            isinstance(r, (int, float)) and not isinstance(r, bool) and 0 < r < 1 for r in e.interior_rings):
        raise ConfigError("edit.interior_rings must be a list of fractions in (0, 1)")
    _num(e.feather_px_at_1080p, "edit.feather_px_at_1080p", 0, 40)
    _num(e.outer_ring_px_at_1080p, "edit.outer_ring_px_at_1080p", 0, 80)
    _num(e.max_scale, "edit.max_scale", 1.0, 3.0)
    _num(e.max_push_in, "edit.max_push_in", 1.0, 2.0)
    _num(e.push_through, "edit.push_through", 1.0, 1.6)
    _num(e.max_rot_deg, "edit.max_rot_deg", 0, 45)
    if e.face_landmarks not in ("off", "auto"):
        raise ConfigError("edit.face_landmarks must be 'off' or 'auto'")
    if not isinstance(e.detect_overlays, bool):
        raise ConfigError("edit.detect_overlays must be true/false")
    if not isinstance(e.rotation_align, bool):
        raise ConfigError("edit.rotation_align must be true/false")
    if e.mask_propagation not in ("track", "sam2"):
        raise ConfigError("edit.mask_propagation must be 'track' or 'sam2'")
    _num(e.output_fps, "edit.output_fps", 1, 120, allow_none=True)
    for k in ("output_width", "output_height"):
        v = getattr(e, k)
        _num(v, f"edit.{k}", 16, 8192, integer=True, allow_none=True)
        if v is not None and v % 2:
            raise ConfigError(f"edit.{k} must be even")
    if (e.output_width is None) != (e.output_height is None):
        raise ConfigError("edit.output_width and edit.output_height must be given together")
    _num(e.crf, "edit.crf", 0, 51, integer=True)
    if e.audio_mode not in ("crossfade", "mute"):
        raise ConfigError("edit.audio_mode must be 'crossfade' or 'mute'")
    _num(e.endpoint_guard, "edit.endpoint_guard", 0, 0.3)
    _num(e.feather_ramp, "edit.feather_ramp", 0, 0.5)
    _num(e.max_mask_disagreement, "edit.max_mask_disagreement", 0, 1)
    _num(e.min_fragment_frac, "edit.min_fragment_frac", 0, 1)
    _num(e.max_invalid_frames, "edit.max_invalid_frames", 0, integer=True)
    for k in ("max_visible_hole_frac", "min_track_confidence", "min_main_component", "max_hole_fraction"):
        _num(getattr(e, k), f"edit.{k}", 0, 1)
    _num(e.max_shape_residual, "edit.max_shape_residual", 0)
    if cfg.match_type not in ("shape", "layout", "motion", "auto"):
        raise ConfigError(f"unknown match_type {cfg.match_type}")
    for k in ("anchor_time_a_s", "anchor_time_b_s"):
        _num(getattr(cfg, k), k, 0, allow_none=True)
    for k in ("anchor_frame_a", "anchor_frame_b"):
        _num(getattr(cfg, k), k, 0, integer=True, allow_none=True)
        if getattr(cfg, k) is not None:
            setattr(cfg, k, int(getattr(cfg, k)))
    for side in ("a", "b"):
        if getattr(cfg, f"anchor_time_{side}_s") is not None and getattr(cfg, f"anchor_frame_{side}") is not None:
            raise ConfigError(f"give anchor_time_{side}_s or anchor_frame_{side}, not both")
    if cfg.anchor_time_b_s is None and cfg.anchor_frame_b is None:
        raise ConfigError("missing required field anchor_time_b_s (or anchor_frame_b)")
    for side in ("a", "b"):
        pts = getattr(cfg.landmarks, side)
        if not isinstance(pts, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 and
                                                all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p) for p in pts):
            raise ConfigError(f"landmarks.{side} must be a list of normalised [x, y] pairs in [0, 1]")
    if len(cfg.landmarks.a) != len(cfg.landmarks.b):
        raise ConfigError("landmarks.a and landmarks.b must have the same length (paired by order)")
    for f in fields(MorphEdit):  # integer fields given as 2.0 -> 2 (validated above)
        if f.type in ("int", "int | None") and getattr(e, f.name) is not None:
            setattr(e, f.name, int(getattr(e, f.name)))
    _num(e.plate_margin_px_at_1080p, "edit.plate_margin_px_at_1080p", 0, 40)
    _num(e.min_mesh_coverage, "edit.min_mesh_coverage", 0, 1)
    if not check_files:
        return
    for k in ("video_a", "video_b"):
        if not os.path.isfile(getattr(cfg, k)):
            raise ConfigError(f"video not found: {getattr(cfg, k)}")
    for k in ("mask_a", "mask_b"):
        p = getattr(cfg, k)
        if p is not None and not os.path.isfile(p):
            raise ConfigError(f"{k} not found: {p}")
    for k in ("mask_sequence_a", "mask_sequence_b"):
        p = getattr(cfg, k)
        if p is not None and not os.path.exists(p):
            raise ConfigError(f"{k} not found: {p}")
    from .media import probe

    pa, pb = probe(cfg.video_a), probe(cfg.video_b)
    da, db = pa.duration, pb.duration
    if cfg.anchor_time_a_s is not None and cfg.anchor_time_a_s > da + 1e-6:
        raise ConfigError(f"anchor_time_a_s={cfg.anchor_time_a_s} is beyond A's duration ({da:.2f}s)")
    for side, info, dur in (("a", pa, da), ("b", pb, db)):
        fr = getattr(cfg, f"anchor_frame_{side}")
        if fr is not None and fr / info.fps > dur + 1e-6:
            raise ConfigError(f"anchor_frame_{side}={fr} is beyond the video ({dur:.2f}s at {info.fps:g} fps)")
    if cfg.anchor_time_b_s is not None and cfg.anchor_time_b_s > db + 1e-6:
        raise ConfigError(f"anchor_time_b_s={cfg.anchor_time_b_s} is beyond B's duration ({db:.2f}s)")
