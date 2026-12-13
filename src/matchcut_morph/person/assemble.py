"""Stream the three parts of the person film into one H.264 encoder."""
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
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


@dataclass(frozen=True)
class MotionStats:
    peak: float
    index: int
    median: float
    ratio: float
    spikes: list[int]


def motion_stats(diffs: list[float], user_last: int, n: int) -> MotionStats:
    """d[i] compares zero-based output frames i and i+1. Include both transition joins."""
    start, stop = max(0, user_last - 1), user_last + n
    index = start + int(np.argmax(diffs[start:stop]))
    peak = diffs[index]
    source = diffs[:start] + diffs[stop:]
    median = float(np.median(source)) if source else 0.0
    ratio = peak / median if median else (float("inf") if peak else 0.0)
    spikes = [i for i in range(max(1, start), min(stop, len(diffs) - 1))
              if diffs[i] > 2 * max(diffs[i - 1], diffs[i + 1]) + 0.5]
    return MotionStats(peak, index, median, ratio, spikes)


@dataclass(frozen=True)
class FilmMeasurements:
    first_mad: float
    last_psnr: float
    motion: MotionStats


@contextmanager
def encoder(path: Path, res: tuple[int, int], fps: float):
    w, h = res
    # Accurate rounding during BGR -> 4:2:0 conversion avoids a systematic
    # dark bias. The scale filter keeps the incoming dimensions unchanged.
    cmd = [media.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an",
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


def assemble(video_a, video_b, analysis: KeyAnalysis | None, edit: PersonEdit, geom: SourceGeometry,
             write: Callable[[np.ndarray], None],
             on_transition: Callable[[int, np.ndarray], None], *,
             film_fps: float = 60.0) -> tuple[dict, int, FilmMeasurements]:
    """Start A using the same timeline as the renderer; B's cut depends on its pulldown scan."""
    edit = edit.at_fps(geom.user_fps)
    fps = edit.output_fps(geom.user_fps)
    previous = None
    diffs = []

    def emit(frame):
        nonlocal previous
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous is not None:
            diffs.append(cv2.norm(previous, gray, cv2.NORM_L1) / gray.size)
        previous = gray
        write(frame)

    # Extend the existing decode by one frame for the transition entry comparison.
    user_last = timeline(edit, geom).user_last
    user_count = 0
    user_step = geom.user_fps / fps
    for i, frame in enumerate(sources.side_frames("A", video_a, 1, user_last + 1), 1):
        resized = cv2.resize(frame, edit.res, interpolation=cv2.INTER_LANCZOS4)
        if i <= user_last:
            while i - 1 == round(user_count * user_step):
                emit(resized)
                user_count += 1
        else:
            first_reference = resized

    count = 0
    first_mad = None

    def transition(frame):
        nonlocal count, first_mad
        if count == 0:
            first_mad = cv2.norm(frame, first_reference, cv2.NORM_L1) / frame.size
        emit(frame)
        on_transition(count, frame)
        count += 1

    meta = render.render_transition(video_a, video_b, analysis, edit, geom=geom, on_frame=transition)
    if count != edit.n or meta["user_last"] != user_last or first_mad is None:
        raise ValueError("rendered transition does not match the edit timeline")
    count += user_count
    meta["output_user_frames"] = user_count
    meta["output_fps"] = fps
    meta["transition_start"] = user_count / fps
    meta["continuation_start"] = count / fps
    meta["a_audio_offset"] = 0.0  # A starts at native frame 1 (time zero).
    meta["b_audio_offset"] = (meta["film_next"] - 1) / film_fps - count / fps
    rows, cols = slice(*geom.film_rows), slice(*geom.film_cols_169)

    def movie_frame(frame):
        crop = cv2.resize(frame[rows, cols], edit.res, interpolation=cv2.INTER_AREA)
        return cv2.flip(crop, 1) if edit.flip_b else crop

    # Sample the native movie at the output rate, starting on the first frame after
    # the ramp. Round absolute offsets so fractional frame rates do not drift.
    movie_count = 0
    step = film_fps / fps
    for offset, frame in enumerate(sources.side_frames("B", video_b, meta["film_next"], geom.film_last_frame)):
        if offset == round(movie_count * step):
            last_output = movie_frame(frame)
        while offset == round(movie_count * step):
            emit(last_output)
            movie_count += 1
    count += movie_count
    last_reference = movie_frame(frame)
    last_psnr = float("inf") if np.array_equal(last_output, last_reference) else cv2.PSNR(last_output, last_reference)
    return meta, count, FilmMeasurements(first_mad, last_psnr, motion_stats(diffs, user_count, edit.n))
