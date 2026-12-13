"""Frame-exact person transition from key-frame analysis and two native clips."""
from collections.abc import Callable
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from . import color, subject
from .camtrack import CameraTrack
from .config import PersonEdit
from .flowinterp import FlowInterpolator, ramp, timeline
from .geometry import Geometry
from .glasses import GlassesFade
from .keyframes import KeyAnalysis, SourceGeometry
from .sources import FilmSource, UserSource
from .weights import Weights, blur_background


def _write(path: Path, image: np.ndarray):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def _warnings(analysis, geometry, flip_b):
    warnings = list(geometry.warnings)
    a, b = ((side.extra or {}).get("pose") for side in (analysis.u, analysis.m))
    if a is not None and b is not None and a[1] * b[1] < 0:
        warnings.append(f"Opposite face yaw (A {a[1]:.1f}°, B {b[1]:.1f}°). "
                        f"Check orientation or try --set flip_b={str(not flip_b).lower()}.")
    return warnings


def _mirror_film(film, ow):
    """Flip the padded source before tracking, flow interpolation and sampling."""
    for j, frame in film.frames.items():
        film.frames[j] = cv2.flip(frame, 1)
    film.pad_o = film.width - ow - film.pad_o


def _face_layers(video_a, film, analysis, edit, geom, timing, meta):
    ow, _ = edit.res
    so = ow / geom.design_w
    geometry = Geometry(analysis, edit, geom)
    warnings = _warnings(analysis, geometry, edit.flip_b)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    user = UserSource(video_a, geom, timing.user_last + 1)
    flow = FlowInterpolator(user, film, geom)
    track = CameraTrack(film, analysis.m.person, edit.res, so, timing.need_j)
    key_a = user[geom.user_key_frame]
    st_u = color.stats(key_a)
    st_m = color.stats(film[0][:, film.pad_o:film.pad_o + ow])
    weights = Weights(analysis, edit, geom, film.margin)
    glasses = None
    if edit.glasses_fade is not None:
        glasses = GlassesFade(key_a, analysis.u, edit.glasses_fade)
    mask_pixels = glasses.pixels if glasses is not None else 0
    meta.update({
        "warnings": warnings, "s": geometry.s, "c": geometry.c.tolist(),
        "camera_track": track.diagnostics, "lab": {"u": st_u.to_dict(), "m": st_m.to_dict()},
        "glasses_detected": mask_pixels > 0, "glasses_mask_pixels": mask_pixels,
        "glasses_fade": list(edit.glasses_fade) if edit.glasses_fade is not None else None,
    })
    for k, t in enumerate(timing.ts):
        e = ramp(t, edit.cam)
        camera = track.at(timing.Tf[k] * geom.film_fps_unique)
        warp = geometry.warp(camera, e, ramp(t, edit.mu))
        maps = warp.maps(*geometry.full)
        tau = timing.tau[k]
        a = flow.user_at(tau)
        if glasses is not None:
            a = glasses.apply(a, tau, t)
        iu = cv2.remap(a, maps.ux, maps.uy, cv2.INTER_LANCZOS4,
                       borderMode=cv2.BORDER_REFLECT_101)
        iu = color.sharpen(iu, edit.sharpen, e, so, geometry.s)
        im = cv2.remap(flow.film_at(timing.Tf[k]),
                       ((maps.ptx + 0.5) * so - 0.5 + film.pad_o).astype(np.float32),
                       ((maps.pty + 0.5) * so - 0.5).astype(np.float32),
                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        iu = color.transfer(iu, st_u, st_m, edit.color_amt * ramp(t, edit.color_u))
        im = color.transfer(im, st_m, st_u, edit.color_amt * (1 - ramp(t, edit.color_m)))

        wq, person = weights.at(t, warp.maps(*geometry.quarter), warp.center)
        yield iu, im, wq, person


def render_transition(
    video_a, video_b, analysis: KeyAnalysis | None, edit: PersonEdit, frames_dir=None,
    geom=SourceGeometry(), debug=0, *, on_frame: Callable[[np.ndarray], None] | None = None,
) -> dict:
    """Render in order, optionally writing PNGs and/or calling on_frame with each uint8 BGR image.

    debug=1 writes quarter-size weights, debug=2 also writes the two graded layers.
    """
    directory = Path(frames_dir) if frames_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    ow, _ = edit.res
    edit = edit.at_fps(geom.user_fps)
    timing = timeline(edit, geom)
    remaining = geom.film_last_frame - geom.film_key_frame + 1
    if geom.pulldown_scan > remaining:
        geom = replace(geom, pulldown_scan=remaining)
    # Long edits scan past the detection window until the join's unique frame is found.
    film = FilmSource(video_b, geom, edit.res, timing.need_j, min_unique=timing.film_next_j,
                      full_width=edit.align == "subject")
    if edit.flip_b:
        _mirror_film(film, ow)
    meta = {
        "user_key_frame": geom.user_key_frame, "film_key_frame": geom.film_key_frame,
        "fps": geom.user_fps, "flip_b": edit.flip_b, "warnings": [], "align": edit.align,
        "n": edit.n, "user_last": timing.user_last, "user_first_in_transition": timing.user_last + 1,
        "film_next": timing.film_next(film.u_of_i), "tau": timing.tau.tolist(), "Tf": timing.Tf.tolist(),
        "res": list(edit.res), "Rint": timing.Rint,
        "bg_defocus_profile": (
            {"bg_blur_in": list(edit.bg_blur_in), "bg_blur_out": list(edit.bg_blur_out)}
            if edit.bg_blur_in is not None else "triangular"
        ),
    }
    if edit.align == "subject":
        layers = subject.layers(video_a, film, edit, geom, timing, meta)
    else:
        layers = _face_layers(video_a, film, analysis, edit, geom, timing, meta)
    for k, (iu, im, wq, person) in enumerate(layers):
        t = timing.ts[k]
        wf = cv2.resize(wq, edit.res, interpolation=cv2.INTER_LINEAR)[..., None]
        iu, im = blur_background(iu, im, person, t, edit)
        out = iu * (1 - wf) + im * wf
        frame = np.clip(out + 0.5, 0, 255).astype(np.uint8)
        if directory is not None:
            _write(directory / f"{k:04d}.png", frame)
            if debug:
                _write(directory / f"w{k:04d}.png", (wq * 255).astype(np.uint8))
            if debug > 1:
                _write(directory / f"u{k:04d}.png", np.clip(iu, 0, 255).astype(np.uint8))
                _write(directory / f"m{k:04d}.png", np.clip(im, 0, 255).astype(np.uint8))
        if on_frame is not None:
            on_frame(frame)

    if directory is not None:
        (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
