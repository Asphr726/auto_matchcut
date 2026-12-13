"""Run the person cut and save its key-frame analysis and edit diagnostics."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from ..media import MediaError
from . import analysis, keyframes, keyselect, sources
from .assemble import FilmMeasurements, assemble, encoder
from .audio import mux_audio
from .config import PersonEdit

SAMPLES = (0, 0.2, 0.35, 0.45, 0.55, 0.7, 0.85, 1.0)


def _stream_facts(path, count, fps, audio):
    """Read container metadata only. The bundled FFmpeg may lack a system ffprobe."""
    try:
        data = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,channels,sample_rate,nb_frames,duration",
            "-of", "json", str(path),
        ])
    except FileNotFoundError:
        sound = (f"AAC stereo audio at {audio['sample_rate']} Hz" if audio["written"] else "no audio stream")
        return f"{count} frames, {count / fps:.6f} s at {fps:g} fps, {sound} (encoder settings)"
    except subprocess.CalledProcessError as exc:
        raise MediaError(f"ffprobe failed for {path}") from exc
    streams = json.loads(data)["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    sounds = [s for s in streams if s["codec_type"] == "audio"]
    if len(videos) != 1 or int(videos[0]["nb_frames"]) != count or len(sounds) != int(audio["written"]):
        raise MediaError(f"expected one video stream with {count} frames in {path}")
    sound = "no audio stream"
    if sounds:
        track = sounds[0]
        if (track["codec_name"] != "aac" or track["channels"] != 2 or
                int(track["sample_rate"]) != audio["sample_rate"] or
                abs(float(track["duration"]) - count / fps) > 1 / fps):
            raise MediaError(f"unexpected audio format or duration in {path}")
        audio["duration"] = float(track["duration"])
        sound = f"AAC stereo audio, {track['sample_rate']} Hz, {track['duration']} s"
    return f"{count} frames, {videos[0]['duration']} s at {fps:g} fps, {sound} (ffprobe)"


def _rate_drift_lines(meta, geom):
    """Estimate only drift introduced by snapped source frame rates.

    A starts on its first native frame; the key frame is its final used frame.
    B's continuation uses the measured native rate. In the transition, its
    unique cadence can use a snapped rate when pulldown has been detected.
    """
    lines = []
    if not math.isclose(geom.user_fps, geom.user_fps_native, rel_tol=1e-12):
        span = geom.user_key_frame - 1
        duration = span / geom.user_fps
        drift = span * abs(1 / geom.user_fps - 1 / geom.user_fps_native)
        lines.append(f"- A maximum rate-snap audio/video drift = {drift:.6f} s over "
                     f"{duration:.6f} s (frames 1–{geom.user_key_frame}, "
                     f"measured {geom.user_fps_native:g} fps, effective {geom.user_fps:g} fps)")
    measured_unique = geom.film_fps_native * (0.4 if geom.pulldown else 1.0)
    if not math.isclose(geom.film_fps_unique, measured_unique, rel_tol=1e-12):
        duration = meta["Tf"][-1]
        drift = duration * abs(geom.film_fps_unique / measured_unique - 1)
        lines.append(f"- B maximum transition rate-snap audio/video drift = {drift:.6f} s over "
                     f"{duration:.6f} s of B source time (measured unique {measured_unique:g} fps, "
                     f"effective unique {geom.film_fps_unique:g} fps); continuation uses the "
                     "measured native rate and has no rate-snap drift")
    return lines


def _report(meta, edit, keys, source, facts, measurements: FilmMeasurements, geom):
    motion = measurements.motion
    last = "identical" if np.isinf(measurements.last_psnr) else f"{measurements.last_psnr:.6f} dB"
    lines = [
        "# Person film", "",
        f"morph.mp4: {facts}.",
        f"Rates: A measured {geom.user_fps_native:g} fps (effective {geom.user_fps:g}), "
        f"B native {geom.film_fps_native:g} fps (unique {geom.film_fps_unique:g}), "
        f"output {edit.output_fps(geom.user_fps):g} fps.",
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
              json.dumps(geom.to_dict(), indent=2), "```"]
    audio = meta["audio"]
    lines += ["", "## Audio", "",
              f"- Written = {audio['written']}" + (f" ({audio['reason']})" if audio["reason"] else ""),
              f"- Sources = {audio['sources']}", f"- Sample rate = {audio['sample_rate']} Hz",
              f"- Equal-power crossfade window (output seconds) = {audio['crossfade_window']}",
              f"- Source times = output time + offset: A {audio['a_offset']:.9f} s, "
              f"B {audio['b_offset']:.9f} s"]
    lines.extend(_rate_drift_lines(meta, geom))
    lines += ["", "## Transition", ""]
    lines.append(f"- Duration = {edit.n / edit.output_fps(geom.user_fps):.6f} s ({edit.n} frames)")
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
        edit = replace(edit, align="subject", key_frames="ends", glasses_fade=None).at_fps(geom.user_fps)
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

    film_fps = geom.film_fps_native
    fps = edit.output_fps(geom.user_fps)
    with encoder(out / "morph.mp4", edit.res, fps) as write:
        meta, count, measurements = assemble(video_a, video_b, keys, edit, geom, write, sample,
                                             film_fps=film_fps)
    meta["align_reason"] = reason
    if warning:
        meta["warnings"].append(warning)
    meta["key_frame_scores"] = [dict(asdict(score), total=score.total) for score in scores]
    meta["audio"] = mux_audio(out / "morph.mp4", video_a, video_b, meta, edit, count, fps)
    facts = _stream_facts(out / "morph.mp4", count, fps, meta["audio"])
    if not cv2.imwrite(str(out / "contact_sheet.png"), sheet):
        raise OSError(f"could not write {out / 'contact_sheet.png'}")
    (out / "transition_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report = _report(meta, edit, keys, source, facts, measurements, geom)
    (out / "report.md").write_text(report, encoding="utf-8")
    sound = f"AAC stereo {meta['audio']['sample_rate']} Hz" if meta["audio"]["written"] else "no audio stream"
    print(f"morph.mp4: {count} frames = {count / fps:.2f}s at {fps:g} fps, {sound} -> {output_dir}")
    return count
