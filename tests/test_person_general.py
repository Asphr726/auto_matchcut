"""M5 person edits on small synthetic clips, plus an offline reference search."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from matchcut_morph import cli, media
from matchcut_morph.person import analysis, geometry, keyselect, pipeline, render, sources
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.flowinterp import timeline
from matchcut_morph.person.keyframes import KeyAnalysis, SideAnalysis, SourceGeometry

ROOT = Path(__file__).resolve().parents[1]


def test_boundary_prior_and_better_interior_match():
    a = keyselect.Candidate(80, 10, 20, 50, 150, 0)
    b = replace(a, frame=1)
    inner_a = replace(a, frame=77, trim=.1)
    inner_b = replace(b, frame=4, trim=.1)
    best = keyselect.rank_pairs([inner_a, a], [inner_b, b])[0]
    assert (best.a, best.b, best.total) == (a, b, 0)
    for mismatch in (dict(yaw=-35), dict(pitch=55), dict(size=150), dict(sharpness=0)):
        best = keyselect.rank_pairs([a], [replace(b, **mismatch), inner_b])[0]
        assert best.b == inner_b
    best = keyselect.rank_pairs([replace(a, yaw=-40), inner_a], [replace(b, yaw=70), inner_b])[0]
    assert (best.a, best.b) == (inner_a, inner_b)


def test_search_uses_native_frame_numbers_and_skips_missing_faces(monkeypatch):
    geom = SourceGeometry(user_key_frame=40, user_fps=12, film_key_frame=3,
                          film_rows=(0, 8), film_cols_169=(1, 9), film_cols_src=(0, 10),
                          design_w=8, design_h=8)
    frames = np.zeros((8, 12, 3), np.uint8)
    frames[:, 1] = 255
    monkeypatch.setattr(media, "probe", lambda _: SimpleNamespace(fps=12))

    def native(side, path, first, last):
        for i in range(first, last + 1):
            frames[:, 2:] = i
            yield frames

    monkeypatch.setattr(sources, "side_frames", native)

    def face(image, side, frame):
        if side == "B":
            np.testing.assert_array_equal(image[:, -1], 255)
        if frame in (34, 9):
            raise analysis.AnalysisError("no face")
        yaw = 0 if frame in (37, 6) else (50 if side == "A" else -50)
        return SimpleNamespace(bbox=np.array([0, 0, 8, 8]), pose=[0, yaw, 0])

    monkeypatch.setattr(analysis, "candidate_face", face)
    selected, scores = keyselect.select_keyframes("a", "b", geom, flip_b=True)
    assert selected == replace(geom, user_key_frame=37, film_key_frame=6)
    assert scores[0].b.sharpness > 0 and scores[0].total < scores[1].total
    monkeypatch.setattr(analysis, "candidate_face", lambda *args: face(None, "A", 34))
    with pytest.raises(analysis.AnalysisError, match="Side A, frame 40.*no face"):
        keyselect.select_keyframes("a", "b", geom)


def test_selection_skips_infeasible_cuts_in_35_frame_movie(monkeypatch):
    geom = SourceGeometry(user_key_frame=13, film_last_frame=35, film_rows=(0, 8),
                          film_cols_169=(0, 12), film_cols_src=(0, 12))
    edit = PersonEdit(res=(24, 16))
    a = keyselect.Candidate(13, 0, 0, 10, 100, 0)
    users = [a, replace(a, frame=10, yaw=14, trim=.1)]
    films = [replace(a, frame=1, yaw=60), replace(a, frame=4, yaw=20, trim=.05),
             replace(a, frame=13, trim=.2), replace(a, frame=34, trim=.55)]
    monkeypatch.setattr(media, "probe", lambda _: SimpleNamespace(fps=60))

    def candidates(side, path, geometry, *args):
        if side == "A":
            return [c for c in users if c.frame <= geometry.user_key_frame]
        return [c for c in films if c.frame <= geometry.film_last_frame]

    monkeypatch.setattr(keyselect, "_candidates", candidates)

    def native(side, path, first, last):
        assert side == "B" and last <= 35
        for i in range(first, last + 1):
            yield np.full((8, 12, 3), (i - 1) // 2, np.uint8)

    monkeypatch.setattr(sources, "side_frames", native)
    # B13 has 22 native frames left but only 11 unique advances. The ramp
    # needs 12. A10 would leave no normal playback before its nine-frame ramp.
    assert keyselect.rank_pairs(users, films)[0].b.frame == 13
    selected, scores = keyselect.select_keyframes("a", "b", geom, edit)
    assert (selected.user_key_frame, selected.film_key_frame) == (13, 4)
    assert [(s.a.frame, s.b.frame) for s in scores] == [(13, 4), (13, 1)]
    # A shorter edit can use the best visual match.
    selected, _ = keyselect.select_keyframes("a", "b", geom, replace(edit, n=2))
    assert selected.film_key_frame == 13

    # With exactly 12 advances only the boundary works. One fewer must fail.
    selected, _ = keyselect.select_keyframes("a", "b", replace(geom, film_last_frame=25), edit)
    assert selected == replace(geom, film_last_frame=25)
    with pytest.raises(analysis.AnalysisError, match="Side B, frame 1.*unique frames"):
        # The detection window (pulldown_scan) no longer bounds the render; the clip end does.
        keyselect.select_keyframes("a", "b", replace(geom, film_last_frame=24), edit)
    with pytest.raises(analysis.AnalysisError, match="Side A, frame 10.*slowdown"):
        keyselect.select_keyframes("a", "b", replace(geom, user_key_frame=10), edit)


def test_reference_pair_selection():
    a, b = ROOT / "video/video.mp4", ROOT / "video/movie.MOV"
    models = analysis._resolve_model_dir() / "insightface/models/buffalo_l"
    if not all(p.is_file() for p in [a, b, *(models / name for name in analysis._FACE_FILES)]):
        pytest.skip("local footage or CPU face models unavailable")
    selected, scores = keyselect.select_keyframes(a, b, SourceGeometry())
    for score in scores:
        print(f"A {score.a.frame} / B {score.b.frame}: {score.total:.6f} {score}")
    assert (selected.user_key_frame, selected.film_key_frame) == (235, 1)
    assert scores[0].total < scores[1].total


@pytest.mark.parametrize("fps,n", [(24, 48), (29.97, 60), (50, 100)])
def test_adaptive_timeline(fps, n):
    geom = SourceGeometry(user_key_frame=73, film_key_frame=13, user_fps=fps, film_fps_unique=25)
    timing = timeline(PersonEdit(), geom)
    assert len(timing.ts) == n
    assert timing.user_last == 73 - timing.Rint - 1
    assert timing.tau[0] * fps == pytest.approx(timing.user_last)
    assert timing.tau[-1] == 72 / fps
    assert timing.Tf[0] == 0
    movie = {i: (i - geom.film_key_frame) // 2 for i in range(13, 65)}
    assert timing.film_next(movie) == 13 + 2 * round(timing.Tf[-1] * 25 + .8)
    assert len(timeline(PersonEdit(n=60), geom).ts) == 60
    short = timeline(PersonEdit(), replace(geom, user_key_frame=3))
    assert short.user_last == 0 and short.tau[0] == pytest.approx(0)


@pytest.mark.parametrize("edit,fps,n", [
    (PersonEdit.global_preset(), 30, 40),
    (PersonEdit.front(), 30, 40),
    (PersonEdit.global_preset(), 59.94, 80),
    (replace(PersonEdit.global_preset(), fps=30), 59.94, 40),
    (PersonEdit(), 30, 60),
    (replace(PersonEdit.global_preset(), duration=1.0), 30, 30),
    (replace(PersonEdit.global_preset(), n=50), 30, 50),
])
def test_transition_length_defaults(edit, fps, n):
    assert edit.at_fps(fps).n == n


@pytest.mark.parametrize("value", [0, -1, float("nan"), True, "1"])
def test_duration_must_be_positive_seconds(value):
    with pytest.raises(ValueError, match="duration"):
        PersonEdit(duration=value)


def _side(cx, cy, size, yaw, roll=0):
    box = np.array([cx, cy, cx, cy]) + np.array([-.5, -.5, .5, .5]) * size
    mask = np.zeros((60, 96), np.float32)
    cv2.circle(mask, (cx, cy), round(size / 2), 1, -1)
    points = np.random.default_rng(7).uniform(-.4, .4, (106, 2)) * size + [cx, cy]
    shoulders = np.array([[-.7, .8], [.7, .8]]) * size + [cx, cy]
    return SideAnalysis(box, points, shoulders, mask, mask, mask,
                        extra={"pose": [5, yaw, roll], "face_count": 2})


@pytest.mark.parametrize("ratio", [1., .99, 1.01, .65, 3.2])
def test_scale_paths_and_endpoint_maps(ratio):
    keys = KeyAnalysis(_side(36, 30, 12, 15), _side(52, 26, 12 * ratio, 18))
    geom = SourceGeometry(design_w=96, design_h=60)
    g = geometry.Geometry(keys, PersonEdit(res=(96, 60), warp_mask=3), geom)
    assert np.isfinite(g.c).all()
    if abs(np.log(ratio)) < .02:
        np.testing.assert_allclose(g.Sfrac(.5), [[1, 0, 8], [0, 1, -2]])
    elif ratio < 1:
        assert g.Sfrac(0)[0, 0] == pytest.approx(1 / ratio)
        np.testing.assert_allclose(g.Sfrac(1), np.eye(2, 3))
    else:
        assert g.s == 2.5 and "capped" in g.warnings[0]
        assert not np.allclose(g.CU[:106], g.CM[:106])
    for t in (0, .5, 1):
        maps = g.warp(np.eye(2, 3), t, t).maps(*g.full)
        assert all(np.isfinite(m).all() and m.dtype == np.float32 for m in maps)
        if t == 0:
            np.testing.assert_allclose((maps.ux, maps.uy), g.full, atol=1e-5)
        if t == 1:
            np.testing.assert_allclose((maps.ptx, maps.pty), g.full, atol=1e-5)


@pytest.mark.parametrize("roll", [-21, -20, -6.4, 20, 21])
def test_roll_threshold(roll):
    side = _side(36, 30, 12, 10, roll)
    expected = np.array([-175, -150, -125, -100, -78]) + (roll if abs(roll) > 20 else 0)
    np.testing.assert_array_equal(geometry._ray_angles(side), expected)


def test_flipped_pose_uses_mirrored_native_crop(monkeypatch):
    geom = SourceGeometry(design_w=8, design_h=4, film_rows=(1, 5), film_cols_169=(1, 9))
    native = np.arange(6 * 12 * 3, dtype=np.uint8).reshape(6, 12, 3)
    seen = []
    face = SimpleNamespace(bbox=np.array([1, 0, 7, 4]), kps=[], landmark_2d_106=np.zeros((106, 2)),
                           landmark_3d_68=np.zeros((68, 3)), pose=[0, 10, 0])
    detector = SimpleNamespace(get=lambda img: seen.append(img) or [face])
    monkeypatch.setattr(analysis, "_face_model", lambda _: detector)
    monkeypatch.setattr(analysis, "_pose_model", lambda _: None)
    monkeypatch.setattr(analysis, "_segmenter_model", lambda _: None)
    monkeypatch.setattr(analysis, "_masks", lambda *args: dict(head=None, headneck=None, person=None))

    def pose(model, image, side, frame, x_offset=0, scale=1):
        if side == "B":
            np.testing.assert_array_equal(image, native[1:5, ::-1])
            assert (x_offset, scale) == (3, 1)
        return np.zeros((33, 3))

    monkeypatch.setattr(analysis, "_pose_points", pose)
    analysis.analyze_keyframes(native[:4, :8], native, geom, flip_b=True)
    np.testing.assert_array_equal(seen[1], native[1:5, 1:9][:, ::-1])


def test_ends_flip_report_and_movie(monkeypatch, tmp_path, capsys):
    geom = SourceGeometry(design_w=96, design_h=60, user_fps=25, user_key_frame=6,
                          film_key_frame=4, film_last_frame=9, film_rows=(0, 60),
                          film_cols_169=(4, 100), film_cols_src=(0, 108), film_fps_native=50)
    keys = KeyAnalysis(_side(36, 30, 12, 15), _side(52, 26, 36, -18))
    # Source detection is covered by test_person_detect.py; stub it with the synthetic geometry.
    monkeypatch.setattr(pipeline.keyframes.SourceGeometry, "detect", lambda *args: geom)
    monkeypatch.setattr(keyselect, "select_keyframes", lambda *args, **kw: pytest.fail("unexpected search"))
    monkeypatch.setattr(render, "CameraTrack", lambda *args: SimpleNamespace(
        at=lambda _: np.eye(2, 3), diagnostics=[]))
    rng = np.random.default_rng(3)
    a = rng.integers(256, size=(60, 96, 3), dtype=np.uint8)
    b = rng.integers(256, size=(10, 60, 108, 3), dtype=np.uint8)
    monkeypatch.setattr(sources, "native_frames", lambda path, first, last:
                        (a if path == "a" else b[i] for i in range(first, last + 1)))

    def analyze(user, film, geometry, *, flip_b):
        assert geometry == geom and flip_b
        np.testing.assert_array_equal(film, b[4])
        return keys

    monkeypatch.setattr(analysis, "analyze_keyframes", analyze)
    frames = []
    original = pipeline.assemble

    def capture(va, vb, keys, edit, geom, write, *args, **kwargs):
        def inspect(frame):
            frames.append(frame)
            write(frame)
        return original(va, vb, keys, edit, geom, inspect, *args, **kwargs)

    monkeypatch.setattr(pipeline, "assemble", capture)
    assert cli.main(["-a", "a", "-b", "b", "-o", str(tmp_path), "--set", "key_frames=ends",
                     "--set", "flip_b=true", "--set", "audio=false",
                     "--set", "n=2", "--set", "res=[96,60]"]) == 0
    log = capsys.readouterr()
    assert "9 frames = 0.36s" in log.out
    report = (tmp_path / "report.md").read_text()
    assert "25 fps" in report and "selected the largest face" in report
    for warning in ("Opposite face yaw", "flip_b=false", "capped at 2.5"):
        assert warning in log.err and warning in report
    meta = json.loads((tmp_path / "transition_meta.json").read_text())
    assert meta["film_next"] == 5 and meta["user_last"] == 4
    for frame, i in zip(frames[5:], (4, 5, 7, 9), strict=True):
        np.testing.assert_array_equal(frame, b[i, :, 4:100][:, ::-1])
    assert media.probe(tmp_path / "morph.mp4").fps == 25


def test_cli_presets_and_overrides(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "render_film", lambda a, b, out, edit: seen.append(edit))
    args = ["-a", "a", "-b", "b", "-o", "out"]
    for options in ([], ["--preset", "person_global"], ["--preset", "person_reference"],
                    ["--preset", "person_reference", "--set", "bg_mode=global"],
                    ["--preset", "person_front"],
                    ["--preset", "person_front", "--set", "bg_mode=global"],
                    ["--set", "n=81", "--preset", "person_front", "--set", "bg_blur=4"]):
        assert cli.main(args + options) == 0
    assert seen == [PersonEdit.global_preset(), PersonEdit.global_preset(), PersonEdit(), PersonEdit(),
                    PersonEdit.front(), PersonEdit.global_preset(), replace(PersonEdit.front(), n=81, bg_blur=4)]
    for invalid in ("flip_b=1", "key_frames=middle"):
        assert cli.main(args + ["--set", invalid]) == 2


def test_film_scan_follows_the_timeline():
    # Reference: the detection window already holds every unique frame the cut needs.
    geom = SourceGeometry()
    assert timeline(PersonEdit(), geom).film_scan(geom) == geom.pulldown_scan == 79
    # A 6 s transition on 24p-in-60p needs unique frames well past the 79-frame window.
    long = timeline(PersonEdit(n=180), geom)
    scan = long.film_scan(geom)
    required = max(long.need_j, long.film_next_j)
    assert required >= 32 and scan > 79
    assert scan * geom.film_fps_unique / geom.film_fps_native >= required + 2
    # Without pulldown every native frame is unique.
    plain = replace(geom, pulldown=False, pulldown_scan=10, film_fps_native=30.0, film_fps_unique=30.0)
    t = timeline(PersonEdit(n=180), plain)
    assert t.film_scan(plain) >= max(t.need_j, t.film_next_j) + 2


def test_film_source_scans_past_detection_window(monkeypatch):
    # 2:3 pulldown-like cadence: every native frame value repeats, so ~40% of frames are unique.
    pattern = [v for k in range(40) for v in [k] * (2 if k % 2 else 3)]
    calls = []

    def native(path, first, last):
        calls.append((first, last))
        for i in range(first, last + 1):
            yield np.full((60, 108, 3), 5 * pattern[i - 1], np.uint8)

    monkeypatch.setattr(sources, "native_frames", native)
    geom = SourceGeometry(design_w=96, design_h=60, film_rows=(0, 60), film_cols_169=(4, 100),
                          film_cols_src=(0, 108), pulldown_scan=10, film_last_frame=len(pattern))
    short = sources.FilmSource("b", geom, (96, 60), need_j=2)
    assert calls == [(1, 10)] and len(short.uniq) == 4
    calls.clear()
    long = sources.FilmSource("b", geom, (96, 60), need_j=12, min_unique=13)
    assert calls == [(1, 10), (11, len(pattern))]
    assert len(long.uniq) == 14 and long.uniq[13] == max(long.u_of_i)
    assert sorted(long.frames) == list(range(13))
    with pytest.raises(ValueError, match="need more unique"):
        sources.FilmSource("b", geom, (96, 60), need_j=len(pattern))
