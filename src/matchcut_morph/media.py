"""Video probing, CFR decoding and H.264 encoding via the static ffmpeg shipped with
``imageio-ffmpeg`` (no system ffmpeg/ffprobe required).

Frame-index semantics
---------------------
Every clip is decoded through the same ``fps=<work_fps>`` filter, so frame ``i`` of a
clip always means the same picture whether decoded at analysis or render resolution.
``time(i) = i / work_fps``.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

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
    n_frames_work: int = 0  # number of frames after CFR resampling at work fps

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


def _even(x: int) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def iter_frames(path: str, work_fps: float, size: tuple[int, int] | None = None,
                start_frame: int = 0, end_frame: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, RGB uint8 frame) for CFR frames ``start_frame <= i < end_frame``.

    The whole stream is decoded from the start (clips are short); this keeps frame
    indices exact and identical between analysis and render passes.
    """
    info = probe(path)
    W, H = size if size is not None else (info.width, info.height)
    vf = f"fps={work_fps}:round=near,scale={W}:{H}:flags=area"
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", path, "-an", "-sn", "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=W * H * 3 * 4)
    nbytes = W * H * 3
    i = 0
    try:
        while True:
            if end_frame is not None and i >= end_frame:
                break
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            if i >= start_frame:
                yield i, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def read_frames(path: str, work_fps: float, size=None, start_frame=0, end_frame=None) -> np.ndarray:
    frames = [f for _, f in iter_frames(path, work_fps, size, start_frame, end_frame)]
    if not frames:
        raise MediaError(f"no frames decoded from {path} in [{start_frame}, {end_frame})")
    return np.stack(frames)



class VideoWriter:
    """Pipe RGB frames to ffmpeg -> H.264 yuv420p MP4 (silent)."""

    def __init__(self, path: str, size: tuple[int, int], fps: float, crf: int = 17, preset: str = "medium"):
        W, H = size
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.size = (W, H)
        cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", f"{fps}", "-i", "-", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.n = 0

    def write(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        if (W, H) != self.size or frame.dtype != np.uint8:
            raise ValueError(f"frame {frame.shape} {frame.dtype} does not match writer size {self.size}")
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.n += 1

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        rc = self.proc.wait()
        if rc != 0:
            raise MediaError(f"ffmpeg encode failed ({rc}): {err}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def probe_output(path: str) -> dict:
    """ffprobe-like check of a rendered file using ffmpeg's stderr banner."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True)
    txt = r.stderr
    info = probe(path)
    n = sum(1 for _ in iter_frames(path, info.fps if info.fps > 0 else 24, (info.width, info.height)))
    return {
        "width": info.width, "height": info.height, "fps": info.fps, "duration": info.duration,
        "codec": info.codec, "yuv420p": "yuv420p" in txt, "n_frames": n,
    }


def mux_crossfade_audio(video: str, a: tuple[str, bool, float, float], b: tuple[str, bool, float, float],
                        fade_s: float, bitrate: str = "192k") -> None:
    """Add a soundtrack to a silent ``video`` in place: ``a`` / ``b`` are (path, has_audio, source
    start s, length s). A's piece plays first, B's piece follows, and the two overlap by ``fade_s``
    (equal-power crossfade). A clip without sound contributes silence; the picture sets the length."""
    parts, inputs = [], ["-i", video]
    for k, (path, has, t0, dur) in enumerate((a, b)):
        dur = max(dur, 1e-3)
        if has:
            inputs += ["-i", path]
            parts.append(f"[{len(inputs) // 2 - 1}:a]atrim=start={t0:.6f}:duration={dur:.6f},asetpts=PTS-STARTPTS,"
                         f"aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={dur:.6f}[s{k}]")
        else:
            parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={dur:.6f}[s{k}]")
    fade = max(0.0, min(fade_s, a[3], b[3]))
    if fade > 1e-3:
        parts.append(f"[s0][s1]acrossfade=d={fade:.6f}:c1=qsin:c2=qsin,apad[aout]")
    else:
        parts.append("[s0][s1]concat=n=2:v=0:a=1,apad[aout]")
    tmp = str(Path(video).with_suffix(".mux.mp4"))
    cmd = [ffmpeg_exe(), "-v", "error", "-y", *inputs, "-filter_complex", ";".join(parts), "-map", "0:v",
           "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate, "-shortest", "-movflags", "+faststart", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        Path(tmp).unlink(missing_ok=True)
        raise MediaError(f"audio mux failed: {r.stderr.strip()[-400:]}")
    os.replace(tmp, video)
