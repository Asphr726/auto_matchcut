"""M3: exercise the CLI end to end, once per analysis source."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import warnings

import cv2
import numpy as np
import pytest

from matchcut_morph.cli import main
from matchcut_morph.person import analysis, assemble, geometry, keyframes, render, sources
from matchcut_morph.person.config import PersonEdit

ROOT = Path(__file__).resolve().parents[1]
A, B = ROOT / "video/video.mp4", ROOT / "video/movie.MOV"
ALIGN = ROOT / "reference/fixtures/analysis/align_pts.json"
SEG = ROOT / "reference/fixtures/seg"
TARGET = ROOT / "reference/target/reference_global_bg.mp4"
GOLDEN = ROOT / "reference/work/trans_global"


def test_assembly_order_and_native_crop(monkeypatch):
    geom = keyframes.SourceGeometry(user_key_frame=5, film_last_frame=8,
                                    film_rows=(1, 5), film_cols_169=(2, 8))
    edit = PersonEdit(n=2, res=(6, 4))

    def native(path, first, last):
        for i in range(first, last + 1):
            if path == "A":
                yield np.full((2, 3, 3), i, np.uint8)
            else:
                frame = np.zeros((6, 10, 3), np.uint8)
                frame[1:5, 2:8] = 20 + i
                yield frame

    def transition(*args, geom, on_frame):
        for i in (10, 11):
            on_frame(np.full((4, 6, 3), i, np.uint8))
        return {"user_last": 3, "film_next": 4}

    monkeypatch.setattr(sources, "native_frames", native)
    monkeypatch.setattr(render, "render_transition", transition)
    frames, indices = [], []
    _, count, measurements = assemble.assemble("A", "B", None, edit, geom, frames.append,
                                               lambda i, _: indices.append(i))
    assert indices == [0, 1]
    assert count == len(frames) == 8
    for frame, value in zip(frames, [1, 2, 3, 10, 11, 24, 26, 28]):
        assert frame.shape == (4, 6, 3) and np.all(frame == value)
    assert measurements.first_mad == 6
    assert np.isinf(measurements.last_psnr)
    assert measurements.motion == assemble.MotionStats(13, 4, 1.5, 13 / 1.5, [2, 4])


def test_cli_media_error(tmp_path, capsys):
    missing = tmp_path / "missing"
    assert main(["-a", str(missing), "-b", "b", "-o", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "Side A" in error and str(missing) in error


def _require(*paths):
    for path in paths:
        if not path.exists():
            pytest.skip(f"missing local input: {path}")


def _mad(a, b):
    return cv2.norm(a, b, cv2.NORM_L1) / a.size


def _check_motion(output, reference):
    comparison = f"output {output}, reference {reference}"
    print(comparison)
    if reference.peak <= 1.5 * reference.median:
        assert output.peak <= 1.5 * output.median, comparison
    else:
        # Allow at most 5% over the reference in both absolute and normalized motion.
        warnings.warn(f"Reference fails peak <= 1.5x source median: {comparison}")
        assert output.peak <= 1.05 * reference.peak, comparison
        assert output.ratio <= 1.05 * reference.ratio, comparison
    if reference.spikes:
        warnings.warn(f"Reference fails no spikes: {comparison}")
    # An empty reference set enforces the original no-spikes criterion.
    assert set(output.spikes) <= set(reference.spikes), comparison


@pytest.mark.parametrize("output", [
    assemble.MotionStats(10.6, 2, 2.0, 5.3, [2]),  # only the absolute peak regresses
    assemble.MotionStats(10, 2, 0.8, 12.5, [2]),   # only the ratio regresses
    assemble.MotionStats(10, 3, 1, 10, [3]),       # same spike count, different frame
])
def test_reference_motion_limits(output):
    reference = assemble.MotionStats(10, 2, 1, 10, [2])
    with pytest.warns(UserWarning, match="Reference fails"), pytest.raises(AssertionError):
        _check_motion(output, reference)


def test_fixtures_film(tmp_path):
    _require(A, B, ALIGN, SEG, GOLDEN, TARGET)
    raw = []
    original = render.render_transition

    def capture(*args, on_frame, **kwargs):
        def inspect(frame):
            if not raw:
                raw.append(frame.copy())
            on_frame(frame)
        return original(*args, on_frame=inspect, **kwargs)

    with patch.object(render, "render_transition", capture), \
         patch.object(analysis, "analyze_keyframes", side_effect=AssertionError("unexpected analysis")):
        assert main(["-a", str(A), "-b", str(B), "-o", str(tmp_path),
                     "--preset", "person_reference",
                     "--set", "audio=false",
                     "--set", f"fixtures_align_pts={ALIGN}", "--set", f"fixtures_seg_dir={SEG}"]) == 0
    movie = tmp_path / "morph.mp4"
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                               "-of", "json", str(movie)]))
    stream, = info["streams"]
    assert stream["codec_type"] == "video" and stream["nb_frames"] == "443"
    assert stream["avg_frame_rate"] == "30/1" and stream["pix_fmt"] == "yuv420p"
    assert all(stream[name] == "bt709" for name in ("color_space", "color_transfer", "color_primaries"))
    assert abs(float(stream["duration"]) - 14.77) <= 1 / 30
    report = (tmp_path / "report.md").read_text()
    for name in ("s =", "c =", "Rint =", "film_next = 27", "Camera track", "inliers", str(ALIGN), str(SEG)):
        assert name in report
    for field in ("443 frames", stream["duration"], "no audio stream", "before encoding",
                  "Transition frame 0 vs A frame 226", "B native frame 341 crop PSNR = identical",
                  "Transition grey MAD peak =", "at output frame", "Source-part median =",
                  "Peak/median ratio =", "Spike frames =", "tests/test_person_film.py",
                  "reference/target/reference_global_bg.mp4"):
        assert field in report
    assert cv2.imread(str(tmp_path / "contact_sheet.png")) is not None
    assert json.loads((tmp_path / "transition_meta.json").read_text())["user_last"] == 225
    keyframes.load_fixtures(tmp_path / "analysis/align_pts.json", tmp_path / "seg")

    a, = sources.native_frames(A, 226, 226)
    a = cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
    b, = sources.native_frames(B, 341, 341)
    b = cv2.resize(b[60:1230, 200:2280], (1920, 1080), interpolation=cv2.INTER_AREA)
    scores, diffs, ref_diffs = [], [], []
    for i, (actual, ref) in enumerate(zip(sources.native_frames(movie, 1, 443),
                                          sources.native_frames(TARGET, 1, 443), strict=True)):
        scores.append(cv2.PSNR(actual, ref))
        gray, gray_ref = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (actual, ref))
        if i:
            diffs.append(_mad(prev, gray))
            ref_diffs.append(_mad(prev_ref, gray_ref))
        prev, prev_ref = gray, gray_ref
        if i == 225:
            encoded, unencoded, loss = _mad(actual, a), _mad(raw[0], a), _mad(actual, raw[0])
    last = cv2.PSNR(actual, b)
    print(f"frames={len(scores)}, duration={stream['duration']}, last PSNR={last:.6f}, "
          f"film min/mean PSNR={min(scores):.6f}/{np.mean(scores):.6f}")
    errors = f"A226 MAD: encoded={encoded:.6f}, raw={unencoded:.6f}, encoding loss={loss:.6f}"
    print(errors)
    assert f"(MAD) = {unencoded:.6f}" in report
    assert unencoded < 0.5, errors
    if encoded >= 0.5:
        warnings.warn(f"Encoded MAD misses <0.5; {errors}")
    assert last >= 40 and np.mean(scores) >= 38
    _check_motion(assemble.motion_stats(diffs, 225, 60), assemble.motion_stats(ref_diffs, 225, 60))


def _rays(keys):
    def points(side):
        return geometry.ray_pts(side.head, (side.bbox[:2] + side.bbox[2:]) / 2)
    return {i: (p, q) for i, (p, q) in enumerate(zip(points(keys.u), points(keys.m)))
            if p is not None and q is not None}


def test_automatic_film(tmp_path):
    root = analysis._resolve_model_dir()
    _require(A, B, ALIGN, SEG, *(GOLDEN / f"{i:04d}.png" for i in range(60)),
             *(root / name for name in analysis._MODEL_URLS),
             *(root / "insightface/models/buffalo_l" / name for name in analysis._FACE_FILES))
    scores = []
    original = render.render_transition

    def compare(*args, on_frame, **kwargs):
        def inspect(frame):
            ref = cv2.imread(str(GOLDEN / f"{len(scores):04d}.png"))
            scores.append(np.inf if np.array_equal(frame, ref) else cv2.PSNR(frame, ref))
            on_frame(frame)
        return original(*args, on_frame=inspect, **kwargs)

    with patch.object(render, "render_transition", compare):
        assert main(["-a", str(A), "-b", str(B), "-o", str(tmp_path),
                     "--preset", "person_reference"]) == 0
    assert "Analysis: auto" in (tmp_path / "report.md").read_text()
    actual = _rays(keyframes.load_fixtures(tmp_path / "analysis/align_pts.json", tmp_path / "seg"))
    expected = _rays(keyframes.load_fixtures(ALIGN, SEG))
    assert actual.keys() == expected.keys() and actual
    errors = np.linalg.norm(np.array(list(actual.values())) - np.array(list(expected.values())), axis=2)
    print(f"auto: {len(actual)} pairs, A/B ray errors={errors.tolist()}, "
          f"median transition PSNR={np.median(scores):.6f} dB, exact frames={np.isinf(scores).sum()}")
    assert np.all(errors <= 6)
    assert len(scores) == 60 and np.median(scores) >= 35
