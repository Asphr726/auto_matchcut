"""Parameters of the two reference person transitions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

Interval = tuple[float, float]


@dataclass(frozen=True)
class PersonEdit:
    n: int = 60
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
    res: tuple[int, int] = (1920, 1080)

    def __post_init__(self):
        if self.bg_mode not in ("front", "global"):
            raise ValueError("bg_mode must be 'front' or 'global'")
        if self.bg_mode == "global" and self.bg is None:
            raise ValueError("global mode requires a bg interval")
        if self.n < 2 or min(self.user_stop, self.soft, self.valid_feather) <= 0:
            raise ValueError("need n >= 2 and positive user_stop, soft and valid_feather")

    @classmethod
    def front(cls) -> PersonEdit:
        return cls(bg_mode="front", bg=None, bg_blur=0)

    @classmethod
    def from_dict(cls, values: dict) -> PersonEdit:
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown PersonEdit keys: {sorted(unknown)}")
        # JSON represents both time intervals and output size as lists.
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    def to_dict(self) -> dict:
        return asdict(self)
