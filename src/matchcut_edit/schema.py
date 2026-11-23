"""Typed config (spec §2) + validation. Only ``video_a``/``video_b`` are required:
cut times and anchors are found automatically; bboxes/fixed times are optional
overrides for artistic control."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass
class EditParams:
    pre_a_s: float = 1.5           # A footage before the cut
    post_b_s: float = 2.0          # B footage after the cut
    min_pre_a_s: float = 0.75      # shortest acceptable A segment (if the shot is short)
    min_post_b_s: float = 1.0
    search_fps: float = 4.0        # coarse candidate sampling rate
    refine_radius_frames: int = 3  # +- native frames (step 1) around the top coarse candidates
    transition: str = "anchor_release"
    hold_s: float = 0.25           # anchor stays locked before the release starts
    release_duration_s: float = 1.0
    min_release_s: float = 0.5     # release is shortened (not below this) if B's shot ends early
    easing: str = "smootherstep"
    dissolve_frames: int = 8
    reveal_duration_s: float = 0.6
    output_fps: float = 24.0
    output_width: int = 1280
    output_height: int = 720
    canvas_mode: str = "match_a"   # match_a: keep A's active aspect, letterbox into output; fill: cover whole frame
    audio_mode: str = "mute"
    crf: int = 17
    min_scale: float = 0.8
    max_scale: float = 1.25
    max_rot_deg: float = 6.0
    max_push_in: float = 1.0       # optional shared zoom of A's end + B's start ("zoom then cut"); 1 = off (spec default:
                                   # A's end stays unchanged). e.g. 1.2 lets same-aspect clips translate without borders
    push_in_s: float = 0.75        # duration of A's push-in ramp before the cut
    circle_anchors: bool = True    # detect circular anchors (wheels, portholes, moons) and align hub-to-hub
    anchor_max_scale: float = 1.7  # wider scale bound when BOTH frames have a reliable circle anchor ...
    anchor_max_upsample: float = 1.5  # ... capped so B is never shown above 1.5x its native resolution
    max_anchor_drift_s: float | None = None  # only with anchor times
    clip_to_shot: bool = True      # keep segments inside one detected shot


@dataclass
class Anchor:
    bbox_xyxy_norm: list[float] | None = None


@dataclass
class PairConfig:
    video_a: str
    video_b: str
    pair_id: str = ""
    anchor_time_a_s: float | None = None
    anchor_time_b_s: float | None = None
    fixed_cut_a_s: float | None = None
    fixed_cut_b_s: float | None = None
    match_type: str = "auto"  # auto | shape | layout | motion
    anchor_a: Anchor = field(default_factory=Anchor)
    anchor_b: Anchor = field(default_factory=Anchor)
    ignore_a: list[list[float]] = field(default_factory=list)  # normalized boxes to ignore (e.g. subtitles)
    ignore_b: list[list[float]] = field(default_factory=list)
    use_models: bool = True
    edit: EditParams = field(default_factory=EditParams)

    def to_dict(self):
        return asdict(self)


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", Path(s).stem, flags=re.UNICODE).strip("_")
    return s[:40] or "clip"


def _check_box(b, name):
    if b is None:
        return
    if len(b) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b):
        raise ConfigError(f"{name}: bbox must be 4 finite numbers")
    x0, y0, x1, y1 = b
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ConfigError(f"{name}: normalized bbox must satisfy 0<=x0<x1<=1, 0<=y0<y1<=1 (got {b}); "
                          "pixel coordinates are not accepted")


def from_dict(d: dict, base_dir: str | None = None) -> PairConfig:
    d = dict(d)
    for k in ("video_a", "video_b"):
        if k not in d:
            raise ConfigError(f"missing required field {k}")
        p = d[k]
        if base_dir and not os.path.isabs(p) and not os.path.exists(p):
            p = os.path.join(base_dir, p)
        d[k] = p
    ed = dict(d.pop("edit", {}) or {})
    if "search_window_s" in ed:  # spec §2 name: +- window around the retrieval anchor times
        ed.setdefault("max_anchor_drift_s", ed.pop("search_window_s"))
    bad = set(ed) - set(EditParams.__dataclass_fields__)
    if bad:
        raise ConfigError(f"unknown edit fields: {sorted(bad)}")
    edit = EditParams(**ed)
    for k in ("anchor_a", "anchor_b"):
        a = d.get(k) or {}
        if not isinstance(a, dict) or set(a) - set(Anchor.__dataclass_fields__):
            raise ConfigError(f"{k} must be an object with optional 'bbox_xyxy_norm'")
    aa = Anchor(**(d.pop("anchor_a", None) or {}))
    ab = Anchor(**(d.pop("anchor_b", None) or {}))
    known = set(PairConfig.__dataclass_fields__)
    unknown = set(d) - known
    if unknown:
        raise ConfigError(f"unknown config fields: {sorted(unknown)}")
    cfg = PairConfig(**d, anchor_a=aa, anchor_b=ab, edit=edit)
    if not cfg.pair_id:
        cfg.pair_id = f"{_slug(cfg.video_a)}__to__{_slug(cfg.video_b)}"
    validate(cfg)
    return cfg


def load(path: str) -> PairConfig:
    if not os.path.isfile(path):
        raise ConfigError(f"config not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"invalid JSON in {path}: {e}") from e
    return from_dict(d, base_dir=str(Path(path).resolve().parent))


def validate(cfg: PairConfig):
    for p in (cfg.video_a, cfg.video_b):
        if not os.path.isfile(p):
            raise ConfigError(f"video not found: {p}")
    e = cfg.edit
    for name, f in EditParams.__dataclass_fields__.items():  # type check every numeric field
        v = getattr(e, name)
        if f.type in ("float", "int", "float | None") and v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ConfigError(f"edit.{name} must be a finite number (got {v!r})")
            if f.type == "int" and int(v) != v:
                raise ConfigError(f"edit.{name} must be an integer (got {v!r})")
    for name in ("pre_a_s", "post_b_s", "min_pre_a_s", "min_post_b_s", "search_fps", "release_duration_s",
                 "output_fps", "reveal_duration_s", "min_release_s", "push_in_s"):
        v = getattr(e, name)
        if not v > 0:
            raise ConfigError(f"edit.{name} must be positive (got {v})")
    if e.refine_radius_frames < 0 or e.dissolve_frames < 0 or e.crf < 0:
        raise ConfigError("refine_radius_frames, dissolve_frames and crf must be >= 0")
    if e.post_b_s + 1e-9 < e.hold_s + e.min_release_s:
        raise ConfigError(f"edit.post_b_s ({e.post_b_s}) must be >= hold_s + min_release_s "
                          f"({e.hold_s + e.min_release_s}) so the release can complete")
    from .camera_path import EASINGS

    if e.easing not in EASINGS:
        raise ConfigError(f"edit.easing must be one of {sorted(EASINGS)}")
    if e.audio_mode != "mute":
        raise ConfigError("edit.audio_mode: only 'mute' is implemented (deterministic silent output)")
    if e.hold_s < 0:
        raise ConfigError("edit.hold_s must be >= 0")
    if e.output_width % 2 or e.output_height % 2 or e.output_width < 16 or e.output_height < 16:
        raise ConfigError("output size must be even and >= 16")
    if e.anchor_max_scale < e.max_scale or not (1.0 <= e.anchor_max_upsample <= 4.0):
        raise ConfigError("need anchor_max_scale >= max_scale and 1 <= anchor_max_upsample <= 4")
    if not (1.0 <= e.max_push_in <= 2.0):
        raise ConfigError("edit.max_push_in must be in [1, 2]")
    if not (0 < e.min_scale <= 1 <= e.max_scale):
        raise ConfigError("need 0 < min_scale <= 1 <= max_scale")
    if e.transition not in ("hard_cut", "aligned_hard_cut", "anchor_release", "dissolve", "shape_reveal", "all"):
        raise ConfigError(f"unknown transition {e.transition}")
    if e.canvas_mode not in ("match_a", "fill"):
        raise ConfigError("edit.canvas_mode must be match_a or fill")
    if cfg.match_type not in ("auto", "shape", "layout", "motion"):
        raise ConfigError(f"unknown match_type {cfg.match_type}")
    _check_box(cfg.anchor_a.bbox_xyxy_norm, "anchor_a")
    _check_box(cfg.anchor_b.bbox_xyxy_norm, "anchor_b")
    for b in cfg.ignore_a + cfg.ignore_b:
        _check_box(b, "ignore region")
    for k in ("anchor_time_a_s", "anchor_time_b_s", "fixed_cut_a_s", "fixed_cut_b_s"):
        v = getattr(cfg, k)
        if v is not None and (isinstance(v, bool) or not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0)):
            raise ConfigError(f"{k} must be a finite non-negative number")
    if (cfg.fixed_cut_a_s is None) != (cfg.fixed_cut_b_s is None):
        raise ConfigError("fixed_cut_a_s and fixed_cut_b_s must be given together")
    from .media import probe

    da, db = probe(cfg.video_a).duration, probe(cfg.video_b).duration
    for k, v, dur in (("anchor_time_a_s", cfg.anchor_time_a_s, da), ("fixed_cut_a_s", cfg.fixed_cut_a_s, da),
                      ("anchor_time_b_s", cfg.anchor_time_b_s, db), ("fixed_cut_b_s", cfg.fixed_cut_b_s, db)):
        if v is not None and v > dur:
            raise ConfigError(f"{k}={v} is beyond the clip duration ({dur:.2f}s)")
