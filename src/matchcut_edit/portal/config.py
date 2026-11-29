"""Configuration for the phone-portal transition (A = phone clip, B = film clip)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


class PortalConfigError(ValueError):
    pass


@dataclass
class Curve:
    """Sub-interval [start, end] of push-in progress u in [0,1], eased."""
    start: float = 0.0
    end: float = 1.0
    easing: str = "smootherstep"  # linear | smoothstep | smootherstep

    def __call__(self, u: float) -> float:
        if self.end <= self.start:
            return 1.0 if u >= self.end else 0.0
        x = min(max((u - self.start) / (self.end - self.start), 0.0), 1.0)
        if self.easing == "linear":
            return x
        if self.easing == "smoothstep":
            return x * x * (3 - 2 * x)
        if self.easing == "smootherstep":
            return x * x * x * (x * (6 * x - 15) + 10)
        if self.easing == "ease_out":  # fast start, gentle landing
            return 1 - (1 - x) ** 3
        raise PortalConfigError(f"unknown easing {self.easing!r}")


@dataclass
class Anchor:
    """Similarity H0: B(ref frame) -> A(frame 0). ``b_pt`` lands on ``a_pt``."""
    scale: float = 0.875
    rot_deg: float = 0.0
    b_pt: tuple = (266.5, 175.0)
    a_pt: tuple = (578.5, 159.2)
    b_ref_frame: int = 0


@dataclass
class PortalConfig:
    a: str = ""                      # phone clip (green screen)
    b: str = ""                      # film clip (letterboxed)
    fps: float = 30.0
    size: tuple = (1280, 720)
    a_drop_dup_mad: float = 0.25     # drop decoded A frames identical to their predecessor (VFR padding)
    b_start: int = 0
    phone_s: float = 1.1
    push_s: float = 1.5
    turn_hold: int = 1               # boomerang: frames to hold at the turnaround
    # screen
    hsv_lo: tuple = (35, 40, 40)
    hsv_hi: tuple = (90, 255, 255)
    inset_px: tuple = (-3.0, -1.0, -1.0, -1.0)  # per edge [top,right,bottom,left]; <0 grows onto the black bezel (hides the glass-reflection fringe on top)
    corner_radius_px: float = 10.0
    matte_feather_px: float = 1.2
    despill_ring_px: float = 8.0
    occluder_band_px: float = 18.0
    # motion
    a_arm_poly: list = field(default_factory=list)
    a_spire_roi: tuple = (568, 108, 606, 166)
    b_tower_roi: tuple = (236, 138, 300, 250)
    b_include_polys: list = field(default_factory=list)
    b_exclude_polys: list = field(default_factory=list)
    b_smooth_sigma: float = 3.0
    anchor: Anchor = field(default_factory=Anchor)
    # optional anchor QA: {"rows": [y0, y1], "a_x": [x0, x1], "b_roi": [x0, y0, x1, y1], "sky_cols": [x0, x1]}
    seam_check: dict | None = None
    # push-in style:
    #   dolly      : the camera dollies toward the phone -- hand/phone (foreground matte
    #                from BiRefNet on the GPU server) grow much faster than the background,
    #                B stays inside the screen AND locked to the background the whole way
    #   screen_push: digital zoom into the phone; B morphs from "transparent window" to
    #                "phone playing the film" (alignment is given up during the push)
    #   portal     : B spreads out of the phone over A (soft expanding portal)
    transition: str = "dolly"
    fg_cache_dir: str = "outputs/cache"  # dolly: cached foreground mattes (computed remotely once)
    fg_bg_boxes: list = field(default_factory=list)  # dolly: A frame-0 boxes [x0,y0,x1,y1] that are background
                                                     # (landmarks the matte glues to the hand); skin stays fg
    screen_fill_margin: float = 0.04  # end of push: screen is this much larger than the frame
    fit_curve: Curve | None = None    # screen_push: window -> fit-to-screen (None = zoom_curve)
    # curves over push-in progress u
    zoom_curve: Curve = field(default_factory=lambda: Curve(0.0, 1.0, "smootherstep"))
    portal_curve: Curve = field(default_factory=lambda: Curve(0.1, 0.85, "smoothstep"))
    stab_release_curve: Curve = field(default_factory=lambda: Curve(0.35, 0.9, "smootherstep"))
    color_curve: Curve = field(default_factory=lambda: Curve(0.2, 1.0, "smoothstep"))
    bars_curve: Curve = field(default_factory=lambda: Curve(0.4, 1.0, "smoothstep"))
    # portal (pixel units, output space)
    portal_feather_px: float = 90.0  # width of the soft advancing front
    portal_falloff_px: float = 60.0  # soft fade toward B's picture edge; closes with the bars curve
    portal_noise_amp_px: float = 40.0
    portal_noise_scale_px: float = 160.0
    seed: int = 0
    r1_overzoom: float = 1.0         # extra zoom of the A layer at u=1 (only visible where A still shows)
    # colour
    color_strength: float = 0.8
    std_ratio_clamp: tuple = (0.5, 2.0)
    # audio
    audio_mode: str = "phone_then_full"  # or "mute"
    phone_band_hz: tuple = (400.0, 3500.0)
    phone_gain_db: float = -10.0
    a_audio_fade_s: float = 0.35
    crf: int = 17

    @staticmethod
    def from_dict(d: dict, base_dir: str | Path = ".") -> "PortalConfig":
        known = {f.name for f in fields(PortalConfig)}
        bad = set(d) - known
        if bad:
            raise PortalConfigError(f"unknown config keys: {sorted(bad)}")
        d = dict(d)
        for k in ("zoom_curve", "portal_curve", "stab_release_curve", "color_curve", "bars_curve", "fit_curve"):
            if d.get(k) is not None:
                d[k] = Curve(**d[k])
        if "anchor" in d:
            d["anchor"] = Anchor(**d["anchor"])
        cfg = PortalConfig(**d)
        for k in ("a", "b"):
            p = Path(getattr(cfg, k))
            if p and not p.is_absolute():
                setattr(cfg, k, str((Path(base_dir) / p).resolve()))
        if cfg.transition not in ("dolly", "screen_push", "portal"):
            raise PortalConfigError(f"transition must be dolly, screen_push or portal, got {cfg.transition!r}")
        if cfg.audio_mode not in ("phone_then_full", "mute"):
            raise PortalConfigError(f"audio_mode must be 'phone_then_full' or 'mute', got {cfg.audio_mode!r}")
        return cfg

    @staticmethod
    def load(path: str | Path) -> "PortalConfig":
        path = Path(path)
        return PortalConfig.from_dict(json.loads(path.read_text()), base_dir=path.parent)

    def to_dict(self) -> dict:
        return asdict(self)
