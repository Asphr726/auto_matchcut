"""Stream the three parts of the silent person film into one H.264 encoder."""
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .. import media
from . import render, sources
from .config import PersonEdit
from .flowinterp import timeline
from .keyframes import KeyAnalysis, SourceGeometry

FPS = 30


@contextmanager
def encoder(path: Path, res: tuple[int, int]):
    w, h = res
    # Accurate rounding during BGR -> 4:2:0 conversion avoids a systematic
    # dark bias. The scale filter keeps the incoming dimensions unchanged.
    cmd = [media.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
           "-vf", "scale=flags=accurate_rnd:out_color_matrix=bt709,"
                  "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
           "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart"]
    with TemporaryDirectory(dir=path.parent) as tmp:
        movie = Path(tmp) / path.name
        try:
            with subprocess.Popen([*cmd, str(movie)], stdin=subprocess.PIPE) as proc:
                def write(frame):
                    if frame.dtype != np.uint8 or frame.shape != (h, w, 3):
                        raise ValueError(f"expected a {w}x{h} uint8 BGR frame")
                    proc.stdin.write(np.ascontiguousarray(frame))

                yield write
        except BrokenPipeError as exc:
            raise media.MediaError(f"ffmpeg stopped encoding {path}") from exc
        if proc.returncode:
            raise media.MediaError(f"ffmpeg encode failed for {path} (exit {proc.returncode})")
        movie.replace(path)


def assemble(video_a, video_b, analysis: KeyAnalysis, edit: PersonEdit, geom: SourceGeometry,
             write: Callable[[np.ndarray], None], on_transition: Callable[[int, np.ndarray], None]) -> tuple[dict, int]:
    """Start A using the same timeline as the renderer; B's cut depends on its pulldown scan."""
    user_last = timeline(edit, geom).user_last
    for frame in sources.side_frames("A", video_a, 1, user_last):
        write(cv2.resize(frame, edit.res, interpolation=cv2.INTER_LANCZOS4))

    count = 0

    def transition(frame):
        nonlocal count
        write(frame)
        on_transition(count, frame)
        count += 1

    meta = render.render_transition(video_a, video_b, analysis, edit, geom=geom, on_frame=transition)
    if count != edit.n or meta["user_last"] != user_last:
        raise ValueError("rendered transition does not match the edit timeline")
    count += user_last
    rows, cols = slice(*geom.film_rows), slice(*geom.film_cols_169)
    for offset, frame in enumerate(sources.side_frames("B", video_b, meta["film_next"], geom.film_last_frame)):
        if offset % 2 == 0:
            write(cv2.resize(frame[rows, cols], edit.res, interpolation=cv2.INTER_AREA))
            count += 1
    return meta, count
