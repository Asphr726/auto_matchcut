"""Coverage for screen-space overlay detection and mask bridging."""
import cv2
import numpy as np

from matchcut_morph import overlay as OV


def _scene_with_subtitle(T=20, H=120, W=200, moving=True):
    rng = np.random.default_rng(0)
    tex = (rng.random((H, W + 2 * T)) * 255).astype(np.uint8)
    tex = np.repeat(tex[..., None], 3, 2)
    frames = []
    for t in range(T):
        f = tex[:, (2 * t if moving else 0):(2 * t if moving else 0) + W].copy()
        # white glyphs with dark outline, a text line at the bottom
        for x in range(40, 160, 14):
            f[92:106, x - 1:x + 9] = 10
            f[93:105, x:x + 8] = 245
        frames.append(f)
    return np.stack(frames)


def test_static_overlay_detected_on_moving_scene():
    fr = _scene_with_subtitle()
    O, st = OV.detect_static_overlay(fr)
    assert O[95:104, 45:150].mean() > 0.8
    assert O[:80].mean() < 0.01
    assert OV.text_bands(O)


def test_static_scene_gives_no_overlay():
    O, st = OV.detect_static_overlay(_scene_with_subtitle(moving=False))
    assert not O.any() and "static" in st["reason"]


def test_bridge_mask_closes_subtitle_gap_only():
    O = np.zeros((120, 200), np.float32)
    O[90:108, 30:170] = 1
    m = np.zeros((120, 200), np.float32)
    m[20:90, 80:120] = 1
    m[108:120, 80:120] = 1           # body below the subtitle band
    out, added = OV.bridge_mask(m, O)
    assert added > 0
    assert cv2.connectedComponents((out > 0.5).astype(np.uint8))[0] - 1 == 1
    assert out[:88].sum() == m[:88].sum()        # nothing added outside the band
    one = np.zeros_like(m)
    one[20:100, 80:120] = 1                       # not split -> untouched
    assert OV.bridge_mask(one, O)[1] == 0

