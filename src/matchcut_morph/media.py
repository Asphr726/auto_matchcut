"""Video probing and ffmpeg discovery for native person-frame decoding."""
from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass

import numpy as np

import imageio_ffmpeg


def ffmpeg_exe() -> str:
    return os.environ.get("MATCHCUT_FFMPEG") or imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class VideoInfo:
    path: str
    width: int  # display-oriented (after rotation)
    height: int
    fps: float
    duration: float
    rotate: int
    codec: str
    has_audio: bool

    def to_dict(self):
        return asdict(self)


class MediaError(RuntimeError):
    pass


def probe(path: str | os.PathLike) -> VideoInfo:
    path = str(path)
    if not os.path.isfile(path):
        raise MediaError(f"video not found: {path}")
    try:
        gen = imageio_ffmpeg.read_frames(path)
        meta = next(gen)
        gen.close()
    except Exception as e:  # pragma: no cover - ffmpeg error text
        raise MediaError(f"cannot probe {path}: {e}") from e
    w, h = meta["size"]  # imageio-ffmpeg already reports the display-oriented (autorotated) size
    rot = int(meta.get("rotate") or 0) % 360
    if rot == 0:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True)
        import re

        m = re.search(r"rotation of (-?[\d.]+) degrees", r.stderr)
        if m:
            rot = int(round(-float(m.group(1)))) % 360  # display-matrix sign convention
    elif rot in (90, 270) and tuple(meta.get("source_size", (w, h))) == (w, h):
        w, h = h, w
    fps = float(meta.get("fps") or 0)
    dur = float(meta.get("duration") or 0)
    if not (w > 0 and h > 0 and np.isfinite(fps) and fps > 0 and np.isfinite(dur) and dur > 0):
        raise MediaError(f"invalid stream parameters for {path}: {meta}")
    return VideoInfo(path=path, width=int(w), height=int(h), fps=fps, duration=dur, rotate=rot,
                     codec=str(meta.get("codec")), has_audio=bool(meta.get("audio_codec")))
