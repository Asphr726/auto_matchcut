"""Person transition presets and reference-compatible edit parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math

Interval = tuple[float, float]

# Practical presets switch in 4/3 s (40 frames at 30 fps); the reference keeps 2 s.
FAST = 4 / 3


@dataclass(frozen=True)
class PersonEdit:
    n: int | None = None
    duration: float = 2.0  # seconds, used when n is None
    fps: float | None = None
    audio: bool = True
    user_stop: float = 0.28
    film_go: Interval = (0.55, 1.0)
    cam: Interval = (0.0, 0.58)
    mu: Interval = (0.20, 0.58)
    head: Interval = (0.25, 0.53)
    reveal: Interval = (0.27, 0.85)
    soft: float = 0.12
    noise_amp: float = 0.07
    body_pri: float = 0.40
    head_grow: float = 0.05
    excl_body: float = 1.0
    color_amt: float = 0.5
    color_u: Interval = (0.05, 0.50)
    color_m: Interval = (0.50, 1.0)
    sharpen: float = 0.6
    valid_feather: float = 30
    seed: int = 3
    warp_mask: float = 0
    bg_mode: str = "global"
    bg: Interval | None = (0.48, 0.78)
    bg_blur: float = 12
    bg_blur_in: Interval | None = None
    bg_blur_out: Interval | None = None
    res: tuple[int, int] = (1920, 1080)
    key_frames: str = "auto"
    flip_b: bool = False
    glasses_fade: Interval | None = None
    align: str = "face"

    def __post_init__(self):
        if self.align not in ("face", "subject"):
            raise ValueError("align must be 'face' or 'subject'")
        if self.fps is not None and (isinstance(self.fps, bool) or
                not isinstance(self.fps, (int, float)) or not math.isfinite(self.fps) or self.fps <= 0):
            raise ValueError("fps must be a positive finite number or None")
        if (isinstance(self.duration, bool) or not isinstance(self.duration, (int, float))
                or not math.isfinite(self.duration) or self.duration <= 0):
            raise ValueError("duration must be a positive finite number of seconds")
        if not isinstance(self.audio, bool):
            raise ValueError("audio must be true or false")
        if self.key_frames not in ("auto", "ends"):
            raise ValueError("key_frames must be 'auto' or 'ends'")
        if not isinstance(self.flip_b, bool):
            raise ValueError("flip_b must be true or false")
        if self.bg_mode not in ("front", "global"):
            raise ValueError("bg_mode must be 'front' or 'global'")
        if self.bg_mode == "global" and self.bg is None:
            raise ValueError("global mode requires a bg interval")
        if (self.bg_blur_in is None) != (self.bg_blur_out is None):
            raise ValueError("bg_blur_in and bg_blur_out must both be set or both be None")
        if self.bg_mode == "front" and self.bg_blur_in is not None:
            raise ValueError("bg_blur_in and bg_blur_out require bg_mode='global'")
        if (self.n is not None and self.n < 2) or min(self.user_stop, self.soft, self.valid_feather) <= 0:
            raise ValueError("need n >= 2 and positive user_stop, soft and valid_feather")

    def at_fps(self, fps: float) -> PersonEdit:
        """Resolve render defaults shared by film, assembly and transition callers.

        Without an explicit n, the length is ``duration`` seconds at the selected
        output rate (otherwise A's).
        """
        edit = replace(self, n=round(self.duration * self.output_fps(fps))) if self.n is None else self
        if edit.align == "subject" and edit.bg_mode == "front":
            edit = replace(edit, bg_mode="global", bg=edit.bg or self.global_preset().bg)
        return edit

    def output_fps(self, source_fps: float) -> float:
        return source_fps if self.fps is None else self.fps

    @classmethod
    def front(cls) -> PersonEdit:
        return cls(duration=FAST, bg_mode="front", bg=None, bg_blur=0)

    @classmethod
    def global_preset(cls) -> PersonEdit:
        # B starts moving as the head switch begins, so it never holds still once it is on screen.
        return cls(duration=FAST, film_go=(0.30, 0.70), head=(0.25, 0.50), reveal=(0.28, 0.52), body_pri=0.7,
                   bg=(0.30, 0.48), bg_blur=26, bg_blur_in=(0.20, 0.32), bg_blur_out=(0.46, 0.60),
                   glasses_fade=(0.22, 0.36))

    @classmethod
    def from_dict(cls, values: dict) -> PersonEdit:
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown PersonEdit keys: {sorted(unknown)}")
        # JSON represents both time intervals and output size as lists.
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    def to_dict(self) -> dict:
        return asdict(self)
