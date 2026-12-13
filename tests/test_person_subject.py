"""Similarity geometry and offline acceptance on the rear-view film cut."""
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchcut_morph.person import analysis, pipeline, subject
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.weights import blur_background


@pytest.mark.parametrize("scale", [.5, 2.25])
def test_similarity_adapts_to_mask_area(scale):
    a = np.zeros((480, 640), np.uint8)
    cv2.ellipse(a, (160, 112), (72, 84), 14, 0, 360, 1, -1)
    b = cv2.warpAffine(a, np.float32([[scale, 0, 80], [0, scale, 24]]), (640, 480))
    fit = subject.fit_similarity(a, b)
    assert fit.scale == pytest.approx(scale, rel=.03)
    np.testing.assert_allclose(fit.translation, [80, 24], atol=5)
    assert fit.iou > .93


def test_subject_defocus_excludes_bright_foreground():
    edit = replace(PersonEdit.global_preset(), align="subject", res=(160, 90), bg_blur=5)
    person = np.zeros((90, 160), np.float32)
    person[:, 40:120] = 1
    image = np.full((90, 160, 3), 16, np.float32)
    image[:, 40:120] = 255
    # High contrast at both edges and zero background support in the centre.
    for layer in blur_background(image, image, person, .4, edit):
        np.testing.assert_allclose(layer, image, atol=.001)


def test_similarity_and_cameras():
    a = np.zeros((360, 640), np.uint8)
    cv2.ellipse(a, (240, 140), (76, 91), 20, 0, 360, 1, -1)
    cv2.rectangle(a, (250, 160), (342, 240), 1, -1)
    scale, dx, dy = 1.24, 72, -16
    b = cv2.warpAffine(a, np.float32([[scale, 0, dx], [0, scale, dy]]), (800, 360))
    fit = subject.fit_similarity(a, b)
    assert fit.scale == pytest.approx(scale, abs=.02)
    np.testing.assert_allclose(fit.translation, [dx, dy], atol=4)
    assert fit.iou > .95

    pad = 56
    for e in [0, .3, .5, .9, 1]:
        ma, mb = fit.cameras(e, pad)
        p = np.array([170, 138])
        q = p * fit.scale + fit.translation
        np.testing.assert_allclose(ma @ [*p, 1], mb @ [*q, 1], atol=1e-4)
        assert ma[0, 0] == pytest.approx(fit.scale ** e)
    np.testing.assert_allclose(fit.cameras(0, pad)[0], np.eye(2, 3))
    np.testing.assert_allclose(mb, [[1, 0, -pad], [0, 1, 0]], atol=1e-4)


def test_letterbox_extension_preserves_camera_and_lands_on_exact_crop():
    frame = np.full((200, 320, 3), 120, np.uint8)
    frame[0] = frame[-1] = 10
    frame[100] = 200
    for scale in (.8, 1):
        camera = np.float32([[scale, 0, 0], [0, scale, 100 * (1 - scale)]])
        rows, adjusted = subject._film_view(frame, camera)
        actual = cv2.warpAffine(frame[rows], adjusted, (320, 200), borderMode=cv2.BORDER_REPLICATE)
        if scale == 1:
            np.testing.assert_array_equal(actual, frame)
        else:
            assert actual.min() == 120
            assert np.all(actual[100] == 200)


def test_rear_view_automatic_alignment(tmp_path):
    video = Path(__file__).resolve().parents[1] / "video"
    a, b = video / "legally_blonde_in.MOV", video / "legally_blonde.mp4"
    root = analysis._resolve_model_dir()
    files = [a, b, root / "selfie_multiclass_256x256.tflite",
             *(root / "insightface/models/buffalo_l" / name for name in analysis._FACE_FILES)]
    if not all(path.is_file() for path in files):
        pytest.skip("rear-view clips or local CPU models unavailable")
    # The approved cut (B alignment frame 5) was tuned on the two-second transition.
    edit = replace(PersonEdit.global_preset(), duration=2.0, res=(480, 270), head=(.22, .42),
                   film_go=(.14, .26), user_stop=.30)
    pipeline.render_film(a, b, tmp_path, edit)
    meta = json.loads((tmp_path / "transition_meta.json").read_text())
    assert meta["align"] == "subject"
    assert any("no face" in w for w in meta["warnings"])
    assert meta["film_alignment_frame"] == 5
    assert meta["hair_iou"] >= .7
    assert 1.1 <= meta["s"] <= 1.35


@pytest.mark.parametrize("src,active", [
    ((16, 144), None),       # no active bounds recorded: fall back to the render columns
    ((32, 128), (16, 144)),  # face-mode margin rounded to zero; clean picture still used
])
def test_subject_canvas_excludes_detected_ui_strips(monkeypatch, src, active):
    from matchcut_morph.person import sources
    from matchcut_morph.person.keyframes import SourceGeometry

    # Native 160x54 frame: picture in columns 16..144, bright UI strips outside.
    geom = SourceGeometry(
        design_w=96, design_h=54, film_key_frame=1, film_last_frame=4,
        film_fps_unique=12, film_fps_native=12, film_rows=(0, 54),
        film_cols_169=(32, 128), film_cols_src=src, film_cols_active=active,
        pulldown=False, pulldown_scan=4,
    )

    def frames(path, first, last):
        for index in range(first, last + 1):
            frame = np.full((54, 160, 3), 40 + index, np.uint8)
            frame[:, :16] = frame[:, 144:] = 255
            yield frame

    monkeypatch.setattr(sources, "native_frames", frames)
    film = sources.FilmSource("b", geom, (96, 54), need_j=1, full_width=True)
    canvas = film[0]
    assert film.pad_o == 16 and film.width == 96 + 32 == canvas.shape[1]
    assert canvas.max() < 255
