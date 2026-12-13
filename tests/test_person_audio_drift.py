"""Report only drift caused by the source cadence snapping."""
from dataclasses import replace
from types import SimpleNamespace

from matchcut_morph.person.assemble import FilmMeasurements, MotionStats
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.keyframes import SourceGeometry
from matchcut_morph.person.pipeline import _rate_drift_lines, _report


def test_drift_reports_selected_a_span_and_snapped_b_transition():
    geom = SourceGeometry(user_key_frame=235, user_fps=30, user_fps_native=29.87,
                          film_fps_native=59.98, film_fps_unique=24, pulldown=True)
    meta = {"Tf": [0, .8]}
    lines = _rate_drift_lines(meta, geom)
    a_drift = 234 * abs(1 / 30 - 1 / 29.87)
    b_drift = .8 * abs(24 / (59.98 * .4) - 1)
    assert len(lines) == 2
    assert f"{a_drift:.6f} s over 7.800000 s" in lines[0]
    assert "frames 1–235, measured 29.87 fps, effective 30 fps" in lines[0]
    assert f"{b_drift:.6f} s over 0.800000 s" in lines[1]
    assert "continuation uses the measured native rate and has no rate-snap drift" in lines[1]


def test_rate_conversion_and_pulldown_are_not_themselves_snapping():
    geom = SourceGeometry(user_fps=24, user_fps_native=24, film_fps_native=60,
                          film_fps_unique=24, pulldown=True)
    assert _rate_drift_lines({"Tf": [0, 1]}, geom) == []
    assert _rate_drift_lines({"Tf": [0, 1]}, replace(geom, film_fps_unique=60,
                                                     pulldown=False)) == []


def test_audio_report_contains_rate_drift_estimates():
    geom = SourceGeometry(user_key_frame=31, user_fps=30, user_fps_native=29,
                          film_fps_native=60, film_fps_unique=60, pulldown=False)
    edit = PersonEdit(n=60)
    side = SimpleNamespace(extra=None)
    keys = SimpleNamespace(u=side, m=side)
    motion = MotionStats(0, 0, 0, 0, [])
    measurements = FilmMeasurements(0, float("inf"), motion)
    meta = dict(user_first_in_transition=1, glasses_detected=False, glasses_fade=None,
                glasses_mask_pixels=0, audio=dict(written=True, reason=None, sources=[],
                sample_rate=48000, crossfade_window=[1, 1.5], a_offset=0, b_offset=0),
                bg_defocus_profile="none", s=1, c=[0, 0], Rint=0, user_last=0,
                film_next=1, Tf=[0, 1], camera_track=[], lab={}, align="face",
                align_reason="faces detected on both sides")
    report = _report(meta, edit, keys, "test", "test", measurements, geom)
    assert "A maximum rate-snap audio/video drift = 0.034483 s over 1.000000 s" in report
    assert "B maximum transition rate-snap" not in report
