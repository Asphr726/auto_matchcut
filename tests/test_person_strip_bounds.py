"""Regression coverage for text in edge-connected interface panels."""
import cv2
import numpy as np
import pytest

from matchcut_morph.person.detect import active_picture


@pytest.mark.parametrize("luminance", [128, 160, 180, 200, 230])
def test_opaque_glyph_over_moving_texture(luminance):
    samples = np.random.default_rng(0).integers(30, 220, (12, 360, 640), dtype=np.uint8)
    for frame in samples:
        cv2.putText(frame, "MENU 123", (3, 140), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, luminance, 1, cv2.LINE_8)

    assert active_picture(samples) == (0, 360, 86, 640)


def test_bottom_panel_text_does_not_crop_picture_columns():
    rng = np.random.default_rng(44)
    samples = rng.integers(30, 220, size=(12, 360, 640), dtype=np.uint8)
    samples[:, 300:, :] = 24
    for frame in samples:
        cv2.putText(frame, "MENU 123", (3, 322), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, 230, 1, cv2.LINE_8)

    assert active_picture(samples) == (0, 300, 0, 640)


def test_glyph_must_persist_across_clip():
    rng = np.random.default_rng(15)
    early = rng.integers(30, 220, size=(12, 360, 640), dtype=np.uint8)
    for frame in early:
        cv2.putText(frame, "MENU 123", (3, 140), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, 230, 1, cv2.LINE_8)
    transient = early.copy()
    transient[9:] = rng.integers(30, 220, size=(3, 360, 640), dtype=np.uint8)

    assert active_picture(transient, glyph_samples=early) == (0, 360, 0, 640)
    assert active_picture(early, glyph_samples=early) == (0, 360, 86, 640)


def test_translucent_glyph_survives_background_contrast_reversal():
    rng = np.random.default_rng(42)
    dark = rng.integers(20, 60, size=(12, 360, 640), dtype=np.uint8)
    bright = rng.integers(200, 240, size=(12, 360, 640), dtype=np.uint8)
    mask = np.zeros((360, 640), dtype=np.uint8)
    cv2.putText(mask, "MENU 123", (3, 140), cv2.FONT_HERSHEY_SIMPLEX,
                .55, 255, 1, cv2.LINE_8)
    for frames in (dark, bright):
        frames[:, mask > 0] = (.2 * frames[:, mask > 0] + .8 * 128).astype(np.uint8)
    samples = np.concatenate((dark[:6], bright[6:]))

    assert active_picture(dark, glyph_samples=dark) == (0, 360, 87, 640)
    assert active_picture(samples, glyph_samples=dark) == (0, 360, 87, 640)


def test_translucent_glyph_survives_mixed_background_contrast():
    rng = np.random.default_rng(15)
    early = rng.integers(30, 70, size=(12, 360, 640), dtype=np.uint8)
    mixed = rng.integers(30, 70, size=(12, 360, 640), dtype=np.uint8)
    bright = rng.integers(190, 230, size=(12, 360, 640), dtype=np.uint8)
    mixed[:, :, 38:] = bright[:, :, 38:]
    mask = np.zeros((360, 640), dtype=np.uint8)
    cv2.putText(mask, "MENU 123", (2, 140), cv2.FONT_HERSHEY_SIMPLEX,
                .55, 255, 1, cv2.LINE_8)
    for frames in (early, mixed):
        frames[:, mask > 0] = (.2 * frames[:, mask > 0] + .8 * 128).astype(np.uint8)

    assert active_picture(early, glyph_samples=early) == (0, 360, 86, 640)
    assert active_picture(mixed, glyph_samples=early) == (0, 360, 86, 640)
