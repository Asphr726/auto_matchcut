"""Native frame decoding and the reference pair's frame indexing."""
from __future__ import annotations

import subprocess
from os import PathLike
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .. import media
from .keyframes import SourceGeometry


def native_frames(path: str | PathLike, first: int, last: int) -> Iterator[np.ndarray]:
    """Yield display-oriented BGR frames, indexed from one, endpoints inclusive.

    Decoding starts at the beginning so that frame numbers are independent of
    seek/keyframe behavior. FFmpeg's default autorotation is left enabled.
    """
    if first < 1 or last < first:
        raise ValueError("expected 1 <= first <= last")
    info = media.probe(path)
    w, h = info.width, info.height
    cmd = [media.ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path),
           "-map", "0:v:0", "-an", "-sn", "-frames:v", str(last),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    # Let ffmpeg report errors directly; an unread stderr pipe can block decoding.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    frame_bytes = w * h * 3
    try:
        for index in range(1, last + 1):
            data = proc.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise media.MediaError(f"could not decode frame {index} from {path}")
            if index >= first:
                yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
        if proc.wait() != 0:
            raise media.MediaError(f"ffmpeg decode failed for {path} (exit {proc.returncode})")
    finally:
        # Kill a decoder abandoned early before closing its pipe: SIGTERM would make it flush
        # into the closed pipe and print broken-pipe errors. Its output is not needed.
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()


def side_frames(side: str, path: str | PathLike, first: int, last: int) -> Iterator[np.ndarray]:
    """A in design coordinates, B native; retain side/frame context on errors.

    File-backed A streams share the cached crop from source inspection. Custom
    in-memory decoders retain their existing frames. ``native_frames`` always
    remains an unmodified native decoder for inspection and reference checks.
    """
    index = first
    try:
        user_geom = None
        if side == "A" and Path(path).is_file():
            from .detect import detect_user_geometry
            user_geom = detect_user_geometry(path)
        for frame in native_frames(path, first, last):
            yield user_geom.user_design(frame) if user_geom is not None else frame
            index += 1
    except media.MediaError as exc:
        raise media.MediaError(f"Side {side}, frame {min(index, last)}: {exc}") from exc


class UserSource:
    """One-based A frames, cached once as float32 for interpolation."""

    def __init__(self, path: str | PathLike, geom: SourceGeometry, first: int):
        self.frames = {
            i: frame.astype(np.float32)
            for i, frame in enumerate(side_frames("A", path, first, geom.user_key_frame), first)
        }

    def __getitem__(self, index: int) -> np.ndarray:
        return self.frames[index]


class FilmSource:
    """Zero-based unique B frames in the reference's prescaled render space."""

    def __init__(self, path: str | PathLike, geom: SourceGeometry,
                 res: tuple[int, int], need_j: int, min_unique: int = 0, *, full_width=False):
        """Scan ``geom.pulldown_scan`` native frames from the key frame, continuing (up to
        ``geom.film_last_frame``) only while unique index ``max(need_j, min_unique)`` is unseen."""
        ow, oh = res
        r0, r1 = geom.film_rows
        c0, c1 = geom.film_cols_169
        s0, s1 = geom.film_cols_src
        fsc = ow / (c1 - c0)
        pad = (c0 - s0) * fsc
        if not full_width and abs(pad - round(pad)) >= 1e-6:
            raise ValueError("film pad must be integral at this resolution")
        self.pad_o = int(round(pad))
        self.width = int(round((s1 - s0) * fsc))
        self.margin = (c0 - s0) / ((c1 - c0) / geom.design_w)
        self.uniq: list[int] = []
        self.u_of_i: dict[int, int] = {}
        self.frames: dict[int, np.ndarray] = {}
        prev = None
        first = geom.film_key_frame
        target = max(need_j, min_unique)
        end = first + geom.pulldown_scan - 1

        def native():
            yield from enumerate(side_frames("B", path, first, end), first)
            # Only long edits get here: decode on, one frame at a time, until the target is seen.
            if len(self.uniq) <= target and end < geom.film_last_frame:
                yield from enumerate(side_frames("B", path, end + 1, geom.film_last_frame), end + 1)

        scan = native()
        for i, frame in scan:
            if i > end and len(self.uniq) > target:
                scan.close()
                break
            gray = cv2.resize(cv2.cvtColor(frame[r0:r1, c0:c1], cv2.COLOR_BGR2GRAY),
                              (260, 146), interpolation=cv2.INTER_AREA).astype(np.float32)
            if not geom.pulldown or prev is None or np.abs(gray - prev).mean() > geom.pulldown_thresh:
                self.uniq.append(i)
                j = len(self.uniq) - 1
                if j <= need_j and full_width:
                    # Preserve the exact playback crop, even when the two extra
                    # strips have fractional prescaled widths. The canvas stops at
                    # the detected picture columns so excluded UI never enters it,
                    # but keeps clean picture that face-mode margins round away.
                    a0, a1 = geom.film_cols_active or (s0, s1)
                    self.pad_o = round((c0 - a0) * fsc)
                    right = round((a1 - c1) * fsc)
                    self.width = self.pad_o + ow + right
                    strips = [(a0, c0, self.pad_o), (c0, c1, ow), (c1, a1, right)]
                    self.frames[j] = np.hstack([
                        cv2.resize(frame[r0:r1, lo:hi], (width, oh), interpolation=cv2.INTER_AREA)
                        for lo, hi, width in strips if width
                    ])
                elif j <= need_j:
                    self.frames[j] = cv2.resize(frame[r0:r1, s0:s1], (self.width, oh),
                                                interpolation=cv2.INTER_AREA).astype(np.float32)
            self.u_of_i[i] = len(self.uniq) - 1
            prev = gray
        if need_j >= len(self.uniq):
            raise ValueError("need more unique movie frames")

    def __getitem__(self, index: int) -> np.ndarray:
        return self.frames[index]
