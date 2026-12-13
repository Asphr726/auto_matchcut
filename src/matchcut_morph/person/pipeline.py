"""Run the person cut and save its key-frame analysis and edit diagnostics."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from ..media import MediaError
from . import analysis, keyframes, keyselect, sources
from .assemble import FilmMeasurements, assemble, encoder
from .config import PersonEdit

SAMPLES = (0, 0.2, 0.35, 0.45, 0.55, 0.7, 0.85, 1.0)


def _stream_facts(path, count, fps):
    """Read container metadata only. The bundled FFmpeg may lack a system ffprobe."""
    try:
        data = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames,duration",
            "-of", "json", str(path),
        ])
    except FileNotFoundError:
        return f"{count} frames, {count / fps:.6f} s at {fps:g} fps, no audio stream (encoder settings)"
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe failed for {path}") from exc
    streams = json.loads(data)["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video" or int(streams[0]["nb_frames"]) != count:
        raise MediaError(f"expected one video stream with {count} frames in {path}")
    return f"{count} frames, {streams[0]['duration']} s at {fps:g} fps, no audio stream (ffprobe)"


def _report(meta, edit, keys, source, facts, measurements: FilmMeasurements, geom):
    motion = measurements.motion
    last = "identical" if np.isinf(measurements.last_psnr) else f"{measurements.last_psnr:.6f} dB"
    lines = [
        "# Person film", "",
        f"morph.mp4: {facts}.",
        "", "## Acceptance (before encoding)", "",
        f"- Transition frame 0 vs A frame {meta['user_first_in_transition']} mean absolute difference "
        f"(MAD) = {measurements.first_mad:.6f}",
        f"- Last output frame vs B native frame {geom.film_last_frame} crop PSNR = {last}",
        f"- Transition grey MAD peak = {motion.peak:.6f} at output frame {motion.index} "
        "(zero-based, compared with the next frame)",
        f"- Source-part median = {motion.median:.6f}",
        f"- Peak/median ratio = {motion.ratio:.6f}",
        f"- Spike frames = {motion.spikes}",
        "", "Reference-film PSNR is measured by `tests/test_person_film.py` against "
        "`reference/target/reference_global_bg.mp4`.",
        "", f"Analysis: {source}", "",
    ]
    lines.append(f"- Alignment = {meta['align']} ({meta['align_reason']})")
    lines.append(f"- Key frames (one-based): A {geom.user_key_frame}, B {geom.film_key_frame}")
    if meta["align"] == "subject":
        hair = f"{meta['hair_iou']:.4f}" if meta["hair_iou"] is not None else "unavailable (too little hair)"
        dx, dy = meta["translation"]
        lines += [
            f"- B alignment frame (zero-based, native) = {meta['film_alignment_frame']}",
            f"- B uses the full film width with the detected window at x = {meta['film_window_x']} output pixels.",
            f"- Hair IoU = {hair}",
            f"- Fit using {meta['alignment_mask']} masks, IoU = {meta['alignment_iou']:.4f}",
            f"- A to B scale = {meta['s']:.4f}, translation in output pixels = ({dx:.2f}, {dy:.2f})",
            "- Glasses fade disabled because subject alignment uses no landmarks.",
        ]
    else:
        for side, data in (("A", keys.u), ("B", keys.m)):
            faces = (data.extra or {}).get("face_count")
            note = "; selected the largest face by bounding box" if faces and faces > 1 else ""
            lines.append(f"- Side {side}: face count = {faces if faces is not None else 'not recorded'}{note}")
        detected = "yes" if meta["glasses_detected"] else "no"
        fade = meta["glasses_fade"]
        lines.append(f"- A glasses detected = {detected}, mask pixels = {meta['glasses_mask_pixels']}, "
                     f"fade interval = {fade if fade is not None else 'off (detection skipped)'}")
    for score in meta.get("key_frame_scores", []):
        lines.append(f"- A {score['a']['frame']} / B {score['b']['frame']} score (lower wins) = "
                     f"{score['total']:.6f} (pose {score['pose']:.6f}, scale {score['scale']:.6f}, "
                     f"blur {score['blur']:.6f}, boundary {score['boundary']:.6f})")
    for warning in meta.get("warnings", []):
        lines.append(f"- **Warning** {warning}")
    lines += ["", "## Detected sources", "", "```json",
              json.dumps(geom.to_dict(), indent=2), "```", "", "## Transition", ""]
    lines.append(f"- Duration = {edit.n / geom.user_fps:.6f} s ({edit.n} frames)")
    lines.append(f"- Background defocus profile = {meta['bg_defocus_profile']}")
    for name in ("s", "c", "Rint", "user_last", "user_first_in_transition", "film_next"):
        lines.append(f"- {name} = {meta[name]}")
    lines.append(f"- Tf_end*{geom.film_fps_unique:g} = {meta['Tf'][-1] * geom.film_fps_unique:.6f}")
    if meta["align"] == "face":
        lines += ["", "## Camera track", "", "| j | inliers | matches |", "|---:|---:|---:|"]
        for row in meta["camera_track"]:
            lines.append(f"| {row['j']} | {row['inliers']} | {row['matches']} |")
        lines += ["", "## Lab statistics", ""]
        for side, stats in meta["lab"].items():
            lines.append(f"- {side}: mean = {stats['mean']}, std = {stats['std']}")
    lines += ["", "## Edit parameters", "", "```json", json.dumps(edit.to_dict(), indent=2), "```", ""]
    return "\n".join(lines)


def render_film(video_a, video_b, output_dir, edit: PersonEdit, *,
                fixtures_align_pts=None, fixtures_seg_dir=None) -> int:
    geom = keyframes.SourceGeometry.detect(video_a, video_b, edit.res)
    edit = edit.at_fps(geom.user_fps)
    scores = []
    if (fixtures_align_pts is None) != (fixtures_seg_dir is None):
        raise ValueError("fixtures_align_pts and fixtures_seg_dir must be provided together")
    keys = None
    warning = None
    source = "auto"
    reason = "align=subject requested"
    if fixtures_align_pts is not None:
        if edit.align == "subject":
            raise ValueError("face fixtures cannot be used with align=subject")
        keys = keyframes.load_fixtures(fixtures_align_pts, fixtures_seg_dir)
        source = f"fixtures ({fixtures_align_pts}, {fixtures_seg_dir})"
        reason = "supplied landmarks"
    elif edit.align == "face":
        ends = geom
        try:
            if edit.key_frames == "auto":
                geom, scores = keyselect.select_keyframes(video_a, video_b, geom, edit)
            a, = sources.side_frames("A", video_a, geom.user_key_frame, geom.user_key_frame)
            b, = sources.side_frames("B", video_b, geom.film_key_frame, geom.film_key_frame)
            keys = analysis.analyze_keyframes(a, b, geom, flip_b=edit.flip_b)
            reason = "faces detected on both sides"
        except analysis.NoFaceError as exc:
            geom, scores = ends, []
            reason = "automatic fallback after missing face"
            warning = f"{exc}. Falling back to subject alignment at the clip boundaries."
            print(f"warning: {warning}", file=sys.stderr)

    out = Path(output_dir)
    if keys is None:
        edit = replace(edit, align="subject", key_frames="ends", glasses_fade=None,
                       bg_mode="global", bg=edit.bg or PersonEdit.global_preset().bg)
        out.mkdir(parents=True, exist_ok=True)
    else:
        keyframes.save_fixtures(keys, out / "analysis/align_pts.json", out / "seg")
    width = 640
    height = round(width * edit.res[1] / edit.res[0])
    sheet = np.zeros((4 * (height + 32), 2 * width, 3), np.uint8)

    def sample(index, frame):
        # Several labels may refer to the same frame for very short edits.
        for tile, t in enumerate(SAMPLES):
            if index == round(t * (edit.n - 1)):
                x, y = tile % 2 * width, tile // 2 * (height + 32)
                sheet[y:y + height, x:x + width] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                cv2.putText(sheet, f"t = {t:.2f}   frame {index}", (x + 12, y + height + 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    film_fps = geom.film_fps_native  # detected native B rate; the continuation samples it at A's rate
    with encoder(out / "morph.mp4", edit.res, geom.user_fps) as write:
        meta, count, measurements = assemble(video_a, video_b, keys, edit, geom, write, sample,
                                             film_fps=film_fps)
    meta["align_reason"] = reason
    if warning:
        meta["warnings"].append(warning)
    meta["key_frame_scores"] = [dict(asdict(score), total=score.total) for score in scores]
    facts = _stream_facts(out / "morph.mp4", count, geom.user_fps)
    if not cv2.imwrite(str(out / "contact_sheet.png"), sheet):
        raise OSError(f"could not write {out / 'contact_sheet.png'}")
    (out / "transition_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = _report(meta, edit, keys, source, facts, measurements, geom)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"morph.mp4: {count} frames = {count / geom.user_fps:.2f}s -> {output_dir}")
    return count
