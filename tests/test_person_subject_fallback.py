"""Small end-to-end checks for face-free subject selection."""
import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from matchcut_morph import cli
from matchcut_morph.person import analysis, assemble, pipeline, render, sources
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.keyframes import SourceGeometry


@pytest.fixture
def synthetic_sources(monkeypatch):
    geom = SourceGeometry(
        design_w=96, design_h=54, user_key_frame=12, user_fps=12,
        film_key_frame=1, film_last_frame=20, film_fps_native=12,
        film_fps_unique=12, film_rows=(0, 54), film_cols_169=(8, 104),
        film_cols_src=(0, 112), pulldown=False, pulldown_scan=20,
    )
    monkeypatch.setattr(pipeline.keyframes.SourceGeometry, "detect", lambda *args: geom)

    def frames(path, first, last):
        for index in range(first, last + 1):
            width = 96 if path == "a" else 112
            image = np.full((54, width, 3), 25 + index, np.uint8)
            cv2.ellipse(image, (width // 2, 18), (10, 9), 0, 0, 360, (50, 90, 140), -1)
            cv2.rectangle(image, (width // 2 - 15, 25), (width // 2 + 15, 53), (90, 120, 160), -1)
            yield image

    def masks(image):
        height, width = image.shape[:2]
        hair = np.zeros((height, width), np.uint8)
        person = np.zeros_like(hair)
        cv2.ellipse(hair, (width // 2, 18), (10, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(person, (width // 2, 18), (10, 9), 0, 0, 360, 1, -1)
        cv2.rectangle(person, (width // 2 - 15, 25), (width // 2 + 15, height - 1), 1, -1)
        return hair, person

    monkeypatch.setattr(sources, "native_frames", frames)
    monkeypatch.setattr(analysis, "subject_masks", masks)
    return geom


def _render(tmp_path, *options):
    return cli.main([
        "-a", "a", "-b", "b", "-o", str(tmp_path),
        "--set", "n=6", "--set", "res=[96,54]", "--set", "audio=false", *options,
    ])


def test_no_face_on_a_falls_back_and_reports_warning(synthetic_sources, monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "_face_model", lambda _: SimpleNamespace(get=lambda image: []))
    assert _render(tmp_path) == 0
    meta = json.loads((tmp_path / "transition_meta.json").read_text())
    report = (tmp_path / "report.md").read_text()
    assert meta["align"] == "subject"
    assert any("Side A" in warning and "no face" in warning for warning in meta["warnings"])
    assert "Warning" in report and "Side A" in report and "no face" in report
    assert meta["glasses_fade"] is None
    assert "glasses" in report.lower()
    assert meta["user_key_frame"] == synthetic_sources.user_key_frame
    assert meta["film_key_frame"] == synthetic_sources.film_key_frame


def test_forced_subject_skips_face_analysis(synthetic_sources, monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        pytest.fail("face model should not run for forced subject alignment")

    monkeypatch.setattr(analysis, "_face_model", unexpected)
    assert _render(tmp_path, "--set", "align=subject") == 0
    meta = json.loads((tmp_path / "transition_meta.json").read_text())
    assert meta["align"] == "subject"
    assert meta["glasses_fade"] is None


def test_tiny_hair_uses_person_and_masks_are_cached(synthetic_sources, monkeypatch):
    seen = []
    original = analysis.subject_masks

    def masks(image):
        seen.append((image.shape[1], int(image[0, 0, 0])))
        hair, person = original(image)
        hair.fill(0)
        hair[18, 48] = 1
        return hair, person

    monkeypatch.setattr(analysis, "subject_masks", masks)
    edit = PersonEdit(align="subject", n=12, res=(96, 54), bg_blur=0)
    frames = []
    meta = render.render_transition("a", "b", None, edit, geom=synthetic_sources, on_frame=frames.append)
    assert meta["alignment_mask"] == "person" and meta["hair_iou"] is None
    assert meta["alignment_iou"] > .99
    expected = {(96, 26 + round(t * 12)) for t in meta["tau"]}
    expected.update((112, 26 + round(t * 12)) for t in meta["Tf"])
    assert sorted(seen) == sorted(expected)
    last = round(meta["Tf"][-1] * 12) + 1
    b, = sources.native_frames("b", last, last)
    np.testing.assert_array_equal(frames[-1], b[:, 8:104])


def test_align_option_validation():
    assert cli._person_edit({"align": "subject"}).align == "subject"
    assert cli._person_edit({}).align == "face"
    with pytest.raises(ValueError, match="align"):
        cli._person_edit({"align": "other"})


def test_front_subject_normalized_at_each_entry(synthetic_sources):
    edit = replace(PersonEdit.front(), align="subject", n=6, res=(96, 54))
    assert edit.bg is None
    resolved = edit.at_fps(synthetic_sources.user_fps)
    assert resolved.bg_mode == "global" and resolved.bg == PersonEdit.global_preset().bg
    direct, assembled = [], []
    render.render_transition("a", "b", None, edit, geom=synthetic_sources, on_frame=direct.append)
    assemble.assemble("a", "b", None, edit, synthetic_sources, lambda _: None,
                      lambda _, frame: assembled.append(frame), film_fps=synthetic_sources.film_fps_native)
    assert len(direct) == edit.n
    np.testing.assert_array_equal(assembled, direct)


def test_poor_subject_fit_warns_in_report(synthetic_sources, monkeypatch, tmp_path):
    def incompatible(image):
        mask = np.zeros(image.shape[:2], np.uint8)
        if image.shape[1] == 96:
            mask[24:29, 8:88] = 1
        else:
            mask[4:52, 52:57] = 1
        return mask, mask

    monkeypatch.setattr(analysis, "subject_masks", incompatible)
    assert _render(tmp_path, "--set", "align=subject") == 0
    assert "**Warning** Poor subject alignment" in (tmp_path / "report.md").read_text()


def test_missed_hair_switches_without_revealing_film_background(synthetic_sources, monkeypatch):
    geom = replace(synthetic_sources, design_w=640, design_h=360, film_rows=(0, 360),
                   film_cols_169=(0, 640), film_cols_src=(0, 640))
    edit = PersonEdit(align="subject", n=5, res=(640, 360), head=(.1, .4), bg=(.6, .9), bg_blur=0)
    mask = np.zeros((360, 640), np.uint8)
    mask[40:320, 200:440] = 1
    monkeypatch.setattr(analysis, "subject_masks", lambda _: (mask, mask))

    def frames(path, first, last):
        frame = np.full((360, 640, 3), 200 if path == "a" else 25, np.uint8)
        frame[mask > 0] = 0 if path == "a" else 240
        if path == "a":
            frame[90:260, 194:200] = 0  # loose strands missed by the mask
        for _ in range(first, last + 1):
            yield frame

    monkeypatch.setattr(sources, "native_frames", frames)
    output = []
    render.render_transition("a", "b", None, edit, geom=geom, on_frame=output.append)
    assert output[0][180, 194, 0] == 0
    # Compare to the same feathered edge above the stray hair.
    clean = int(output[2][68, 194, 0])
    assert clean > 175
    assert output[2][180, 194, 0] == pytest.approx(clean, abs=3)
    assert output[2][180, 320, 0] == 240
    assert output[-1][180, 194, 0] == 25
