"""CPU-only source inspection, in display-oriented native pixel coordinates.

No fps/scale filter participates in decoding. Small grey thumbnails are used only
for cadence decisions, never as render sources. Inspection is cached by file
identity so analysis, A's leading section and its transition use the same crop.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from math import gcd
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .. import media
from .keyframes import SourceGeometry


def _identity(path):
    p = Path(path).resolve()
    st = p.stat()
    return str(p), st.st_mtime_ns, st.st_size


def _count_frames(path) -> int:
    # Container nb_frames is unreliable (the reference MOV says 344, decodes 341).
    # A null sink counts decoded frames without changing their cadence or pixels.
    result = subprocess.run([
        media.ffmpeg_exe(), '-v', 'error', '-nostdin', '-i', str(path),
        '-map', '0:v:0', '-an', '-sn', '-fps_mode', 'passthrough',
        '-progress', 'pipe:1', '-f', 'null', '-',
    ], capture_output=True, text=True)
    counts = [int(line.split('=', 1)[1]) for line in result.stdout.splitlines()
              if line.startswith('frame=')]
    if result.returncode or not counts or counts[-1] < 1:
        raise media.MediaError(f'cannot count decoded frames from {path}: {result.stderr.strip()}')
    return counts[-1]


def _sample_frames(path, indices, info):
    """Read only selected one-based frames, retaining native BGR-to-grey pixels."""
    indices = sorted(set(indices))
    # Select before pixel conversion/output so unneeded full-resolution frames
    # stay inside FFmpeg. Frame numbers still come from decoding from the start.
    selection = '+'.join(f'eq(n\\,{i - 1})' for i in indices)
    cmd = [
        media.ffmpeg_exe(), '-v', 'error', '-nostdin', '-i', str(path),
        '-map', '0:v:0', '-an', '-sn', '-vf', f'select={selection}',
        '-frames:v', str(len(indices)), '-fps_mode', 'passthrough',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-',
    ]
    frame_bytes = info.width * info.height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 4)
    samples = {}
    try:
        for index in indices:
            data = proc.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise media.MediaError(f'could not sample frame {index} from {path}')
            frame = np.frombuffer(data, np.uint8).reshape(info.height, info.width, 3)
            samples[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if proc.wait() != 0:
            raise media.MediaError(f'ffmpeg sampling failed for {path} (exit {proc.returncode})')
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()
    return samples


def _bounds(good: np.ndarray) -> tuple[int, int]:
    indices = np.flatnonzero(good)
    return (int(indices[0]), int(indices[-1]) + 1) if len(indices) else (0, len(good))


def _persistent_glyph(samples, mean, mask, box):
    """Confirm glyph edges across shots despite translucent fill changing value."""
    x, y, w, h = box
    roi = mean[y:y+h, x:x+w]
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    for sample in samples:
        roi = np.asarray(sample[y:y+h, x:x+w], np.float32)
        sx = cv2.Sobel(roi, cv2.CV_32F, 1, 0)
        sy = cv2.Sobel(roi, cv2.CV_32F, 0, 1)
        sharpness = np.hypot(sx, sy)
        # Most strokes must stay sharp and aligned with their original edges.
        # Contrast can reverse across a shot change or within the same glyph.
        projection = sx * gx + sy * gy
        threshold = .5 * sharpness * magnitude
        sharp = sharpness > 60
        forward = (sharp & (projection > threshold))[mask].mean()
        reverse = (sharp & (projection < -threshold))[mask].mean()
        # 0.75: overlay edges persist in nearly every sample at either polarity; uncorrelated texture matches ~1/2 to 2/3.
        if forward + reverse < .75:
            return False
    return True


def _text_strips(mean, std, bounds, glyph_stats=None, samples=None):
    """Exclude edge UI strips, not subtitles or isolated still scene details.

    Group several stationary, sharp, low-saturation-like luminance strokes into
    text lines. A mostly stationary band adjacent to moving picture is also UI.
    The latter catches text on a solid interface background. The former catches
    semi-transparent screen-recording watermarks, even when their glyph fill is
    too dim for overlay.detect_static_overlay's bright-subtitle heuristic.
    """
    y0, y1, x0, x1 = bounds
    h, w = mean.shape
    # Translucent glyphs blend with changing picture underneath them. Retain
    # their short-window candidates, but confirm their edges clip-wide below.
    glyph_mean, glyph_std = (mean, std) if glyph_stats is None else glyph_stats
    gx = cv2.Sobel(glyph_mean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(glyph_mean, cv2.CV_32F, 0, 1, ksize=3)
    sharp = np.hypot(gx, gy) > 60
    # Opaque text near the background's mean is visible in temporal spread.
    sx = cv2.Sobel(glyph_std, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(glyph_std, cv2.CV_32F, 0, 1, ksize=3)
    sharp |= np.hypot(sx, sy) > 60
    moving = cv2.blur(glyph_std, (51, 51)) > 4
    strokes = ((glyph_std < 3) & sharp & (glyph_mean > 50) & moving).astype(np.uint8)
    kx, ky = max(5, round(w * .0125) | 1), max(3, round(h * .008) | 1)
    groups = cv2.dilate(strokes, np.ones((ky, kx), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    _, stroke_labels, stroke_stats, _ = cv2.connectedComponentsWithStats(strokes)
    raw_counts = np.bincount(labels.ravel(), weights=strokes.ravel(), minlength=n)
    pad = max(1, round(h / 645))
    # Solid UI panels have static backgrounds as well as glyphs. Restrict this
    # to edge-connected bands so a still subject or subtitle cannot remove rows.
    if (std[y0:y1, x0:x1] > 2).mean() > .1:
        for vertical in (False, True):
            roi = mean[y0:y1, x0:x1]
            noise = std[y0:y1, x0:x1]
            spatial_axis = 0 if vertical else 1
            stationary = (noise < 3).mean(spatial_axis) > .95
            background = (np.quantile(roi, .7, axis=spatial_axis) -
                          np.quantile(roi, .1, axis=spatial_axis)) < 8
            text = (cv2.Sobel(roi, cv2.CV_32F, 1, 0) ** 2 +
                    cv2.Sobel(roi, cv2.CV_32F, 0, 1) ** 2 > 60 ** 2).mean(spatial_axis) > .015
            length = len(stationary)
            cuts = [0, length]
            for side in (0, 1):
                seq = stationary if side == 0 else stationary[::-1]
                count = next((i for i, flag in enumerate(seq) if not flag), length)
                # A scene may start with a few still rows too. Stop at the last
                # uniform-background line, allowing dense glyph rows inside the
                # panel without absorbing those still picture rows.
                bg = background if side == 0 else background[::-1]
                last_background = np.flatnonzero(bg[:count])
                count = int(last_background[-1]) + 1 if len(last_background) else 0
                text_band = text[:count] if side == 0 else text[length-count:]
                panel = roi.T if vertical else roi
                panel = panel[:count] if side == 0 else panel[length-count:]
                # Test the panel as a whole: dense glyph rows need not have a
                # uniform background on every individual row. Colored static
                # test-pattern bars, however, are not a uniform UI panel.
                uniform = panel.size and np.quantile(panel, .5) - np.quantile(panel, .05) < 8
                if 3 <= count < .3 * length and text_band.any() and uniform:
                    cuts[side] = count if side == 0 else length - count
            if vertical:
                x0, x1 = x0 + cuts[0], x0 + cuts[1]
            else:
                y0, y1 = y0 + cuts[0], y0 + cuts[1]

    # Remove panels before testing glyph bounds: text in an excluded bottom
    # bar must not also remove real picture columns on its left or right.
    for label in range(1, n):
        x, y, bw, bh, _ = stats[label]
        if raw_counts[label] < max(12, w * h * .00002) or bw < 2 * bh or bh < 5:
            continue
        components = np.unique(stroke_labels[(labels == label) & (strokes > 0)])
        if (stroke_stats[components, cv2.CC_STAT_HEIGHT] >= 3).sum() < 2:
            continue  # Parallel one-pixel picture edges are not glyphs.
        # Only lines entirely in the outer 15% can define interface strips.
        right = x >= x0 + .85 * (x1 - x0)
        left = x + bw <= x0 + .15 * (x1 - x0)
        if not (left or right) or y < y0 or y + bh > y1:
            continue
        mask = ((labels[y:y+bh, x:x+bw] == label) & (strokes[y:y+bh, x:x+bw] > 0))
        # Fixed glyph pixels need not keep their edges against moving texture.
        noise = std[y:y+bh, x:x+bw]
        texture_spread = np.median(noise[~mask]) if (~mask).any() else 0
        stationary = np.quantile(noise[mask], .75) < min(3, .25 * texture_spread)
        if not stationary and samples is not None and not _persistent_glyph(samples, glyph_mean, mask, (x, y, bw, bh)):
            continue
        if right:
            x1 = min(x1, int(x - pad))
        elif left:
            x0 = max(x0, int(x + bw + pad))
    return y0, y1, x0, x1


def active_picture(samples: np.ndarray, *, glyph_samples=None) -> tuple[int, int, int, int]:
    """Half-open bounds from clip-wide samples, with optional local glyph samples."""
    a = np.asarray(samples, np.float32)
    mean, std = a.mean(0), a.std(0)
    # Mean AND spatial variance distinguish black bars from dark detailed shots.
    rows = ~((mean.mean(1) < 8) & (mean.var(1) < 16))
    y0, y1 = _bounds(rows)
    roi = mean[y0:y1]
    cols = ~((roi.mean(0) < 8) & (roi.var(0) < 16))
    x0, x1 = _bounds(cols)
    if len(a) >= 6:
        glyph_stats = None
        if glyph_samples is not None:
            glyphs = np.asarray(glyph_samples, np.float32)
            glyph_stats = glyphs.mean(0), glyphs.std(0)
        y0, y1, x0, x1 = _text_strips(mean, std, (y0, y1, x0, x1), glyph_stats, samples)
    return y0, y1, x0, x1


def _validate_resolution(res):
    if len(res) != 2 or any(type(v) is not int or v <= 0 for v in res):
        raise ValueError('res must contain two positive integers')
    if res[0] * 9 != res[1] * 16:
        raise ValueError('source detection supports only 16:9 output resolutions')


def _aspect_crop(bounds, res):
    _validate_resolution(res)
    y0, y1, x0, x1 = bounds
    rw, rh = res
    width, height = x1 - x0, y1 - y0
    # Keep the limiting dimension in full; rounding the other to a pixel avoids
    # throwing away up to eight extra rows in tiny 16:9 sources.
    cw = min(width, round(height * rw / rh))
    ch = min(height, round(width * rh / rw))
    if cw < 1 or ch < 1:
        raise media.MediaError('active picture is too small for the output aspect ratio')
    left, top = x0 + (x1 - x0 - cw) // 2, y0 + (y1 - y0 - ch) // 2
    return (top, top + ch), (left, left + cw)


@lru_cache(maxsize=8)
def _inspect(path, mtime, size):
    info = media.probe(path)
    count = _count_frames(path)
    # Picture/UI decisions must span shots: a locked-off scene can otherwise
    # look like a solid interface panel. The separate cadence scan stays local.
    indices = set(np.linspace(1, count, min(12, count), dtype=int))
    glyph_scan = min(79, count)
    glyph_indices = set(np.linspace(1, glyph_scan, min(12, glyph_scan), dtype=int))
    needed = indices | glyph_indices
    samples = _sample_frames(path, needed, info)
    bounds = active_picture(np.stack([samples[i] for i in sorted(indices)]),
                            glyph_samples=np.stack([samples[i] for i in sorted(glyph_indices)]))
    return info, count, bounds


def detect_user_geometry(path) -> SourceGeometry:
    info, count, bounds = _inspect(*_identity(path))
    rows, cols = _aspect_crop(bounds, (1280, 720))
    return SourceGeometry(user_key_frame=count, user_fps=_nominal_fps(info.fps),
                          user_fps_native=info.fps, user_rows=rows, user_cols_169=cols)


def _nominal_fps(measured):
    """Keep fractional standards; tolerate isolated timestamp gaps in CFR clips.

    media.probe reports average fps rounded to two decimal places. The reference
    A has one doubled timestamp interval, so its 30p images probe as 29.87 fps.
    Both measured and effective rates remain available in the source report.
    """
    for rate in (24, 30, 60, 120):
        fractional = rate * 1000 / 1001
        if abs(measured - fractional) <= .006:
            return measured
    nominal = round(measured)
    return float(nominal) if abs(measured - nominal) <= .005 * nominal else measured


def _cadence(differences, fps):
    """Separate a low-noise repeat cluster from changed pictures conservatively."""
    d = np.asarray(differences, np.float64)
    if len(d) < 8:
        return False, .3, fps
    # Repeats in 24->60 pulldown occupy ~60% of intervals. A quantile
    # separation also avoids interpreting one camera cut as a repeat cluster.
    low, high = np.quantile(d, [.55, .75])
    threshold = max(.01, float(np.sqrt(max(low, .0001) * max(high, .0001))))
    threshold = min(max(threshold, low * 1.5), high * .5) if high > 4 * max(low, .005) else threshold
    ratio = (1 + int((d > threshold).sum())) / (len(d) + 1)
    pulldown = high > 4 * max(low, .005) and .32 <= ratio <= .48 and 55 <= fps <= 65
    # 24p in 60p (or 23.976 in 59.94) is a known rational cadence;
    # using 32/79 here would introduce a clip-length-dependent timing error.
    unique_fps = _nominal_fps(fps) * .4 if pulldown else fps
    return bool(pulldown), float(threshold), unique_fps


def detect_source_geometry(video_a, video_b, res=(1920, 1080)) -> SourceGeometry:
    """Inspect both clips, using decoded frame counts for their endpoints."""
    from .sources import native_frames
    _validate_resolution(res)
    try:
        user = detect_user_geometry(video_a)
    except (OSError, media.MediaError) as exc:
        raise media.MediaError(f'Side A ({video_a}): {exc}') from exc
    try:
        info, count, active = _inspect(*_identity(video_b))
        rows, cols = _aspect_crop(active, res)
        width = cols[1] - cols[0]
        # The symmetric camera margin is shrunk by the smallest amount that
        # puts its prescaled offset on an integer output pixel. Reference:
        # available=200, step=13 -> margin=195 -> [5:2475].
        step = width // gcd(width, res[0])
        margin = min(cols[0] - active[2], active[3] - cols[1])
        margin = margin // step * step
        source = cols[0] - margin, cols[1] + margin
        prev, differences = None, []
        scan = min(79, count)
        for frame in native_frames(video_b, 1, scan):
            gray = cv2.resize(cv2.cvtColor(frame[slice(*rows), slice(*cols)], cv2.COLOR_BGR2GRAY),
                              (260, 146), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev is not None:
                differences.append(float(np.abs(gray - prev).mean()))
            prev = gray
        pulldown, threshold, fps = _cadence(differences, info.fps)
        uniq = tuple([1] + [i + 2 for i, d in enumerate(differences) if not pulldown or d > threshold])
        notes = (
            'Edge-connected black bars use luminance mean/variance; static text groups exclude UI.',
            f'Render margins shrink to multiples of {step} source pixels for an integral output offset.',
            f'B native rate is the unsnapped media.probe average ({info.fps:g} fps); '
            f'unique cadence is {fps:g} fps.',
        )
        if user.user_fps != user.user_fps_native:
            notes += (f'A measured {user.user_fps_native:g} fps uses nominal {user.user_fps:g} fps '
                      'within 0.5% to tolerate isolated timestamp gaps.',)
        return replace(user, film_rows=rows, film_cols_169=cols, film_cols_src=source,
                       film_cols_active=(int(active[2]), int(active[3])),
                       film_fps_native=info.fps, film_fps_unique=fps, pulldown=pulldown,
                       pulldown_thresh=threshold, pulldown_scan=scan, film_uniq=uniq,
                       film_last_frame=count, detection_notes=notes)
    except (OSError, media.MediaError) as exc:
        raise media.MediaError(f'Side B ({video_b}): {exc}') from exc


def detection_report(geom: SourceGeometry) -> dict:
    """Return the geometry and cadence diagnostics without decoding again."""
    return geom.to_dict()
