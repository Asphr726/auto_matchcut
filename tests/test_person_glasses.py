"""Eyeglass detection and the improved global transition preset."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.flowinterp import FlowInterpolator, ramp, timeline
from matchcut_morph.person.geometry import Geometry
from matchcut_morph.person.glasses import GlassesFade, glasses_mask
from matchcut_morph.person.keyframes import SourceGeometry, load_fixtures
from matchcut_morph.person.render import render_transition


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "reference/work"
FIXTURES = ROOT / "reference/fixtures"
A, B = ROOT / "video/video.mp4", ROOT / "video/movie.MOV"


def require(*paths):
    for path in paths:
        if not path.exists():
            pytest.skip(f"missing local input: {path}")


@pytest.fixture(scope="module")
def keys():
    require(FIXTURES / "analysis/align_pts.json", FIXTURES / "seg")
    return load_fixtures(FIXTURES / "analysis/align_pts.json", FIXTURES / "seg")


@pytest.fixture(scope="module")
def key_a():
    path = WORK / "frames/v/0235.png"
    require(path)
    return cv2.imread(str(path))


def test_reference_key_frame_detection(keys, key_a):
    path = WORK / "frames/m/0001.png"
    require(path)
    b = SourceGeometry().film_key_design(cv2.imread(str(path)))
    mask_a, _ = glasses_mask(key_a, keys.u.lmk106, keys.u.bbox, keys.u.head)
    mask_b, _ = glasses_mask(b, keys.m.lmk106, keys.m.bbox, keys.m.head)
    assert np.count_nonzero(mask_a) > 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask_a, connectivity=8)
    extent = stats[1:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max()
    assert extent >= 0.4 * (keys.u.bbox[2] - keys.u.bbox[0])
    assert not np.any(mask_b)


def test_fade_reuses_inpaint_when_a_stops(keys, key_a):
    a = key_a.astype(np.float32)
    fade = GlassesFade(a, keys.u, (0.2, 0.4))
    with patch.object(cv2, "inpaint", wraps=cv2.inpaint) as inpaint:
        assert fade.apply(a, tau=1, t=0.2) is a
        inpaint.assert_not_called()
        partial = fade.apply(a, tau=2, t=0.3)
        clean = fade.apply(a, tau=2, t=0.4)
        inpaint.assert_called_once()
        np.testing.assert_allclose(partial, (a + clean) / 2)
        assert not np.array_equal(a, clean)
        fade.apply(a, tau=3, t=0.5)
        assert inpaint.call_count == 2


def test_alignment_skips_key_frame_and_falls_back_on_failure(keys, key_a):
    fade = GlassesFade(key_a, keys.u, (0.2, 0.4))
    frame = key_a.astype(np.float32)
    moving = np.roll(frame, 3, axis=1)
    with patch.object(cv2, "findTransformECC", side_effect=cv2.error("no convergence")) as ecc:
        fade.apply(frame, tau=1, t=0.4)
        ecc.assert_not_called()
        np.testing.assert_array_equal(fade.aligned_mask, fade.mask)
        fade.apply(moving, tau=2, t=0.4)
        ecc.assert_called_once()
        np.testing.assert_array_equal(fade.aligned_mask, fade.mask)
        fade.apply(moving, tau=2, t=0.5)
        ecc.assert_called_once()


@pytest.mark.parametrize("t", [0.3, 0.4])
def test_fade_clips_inpaint_input_and_preserves_unmasked_pixels(keys, t):
    frame = np.full((80, 100, 3), 180, np.float32)
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[39:42, 20:80] = 1
    frame[mask > 0] = 0
    with patch("matchcut_morph.person.glasses.glasses_mask", return_value=(mask, mask)):
        fade = GlassesFade(frame, keys.u, (0.2, 0.4))
    frame[0, 0] = [-20.25, 260.75, 128.25]
    frame[0, 1] = [300.0, -10.0, 1.5]
    with patch.object(cv2, "inpaint", wraps=cv2.inpaint) as inpaint:
        result = fade.apply(frame, tau=1, t=t)
    input_image = inpaint.call_args.args[0]
    np.testing.assert_array_equal(input_image[0, 0], [0, 255, 128])
    np.testing.assert_array_equal(input_image[0, 1], [255, 0, 2])
    np.testing.assert_array_equal(result[mask == 0], frame[mask == 0])
    assert np.any(result[mask > 0] != frame[mask > 0])


def test_fade_tracks_moving_reference_face(keys, key_a):
    geom = SourceGeometry()
    edit = replace(PersonEdit.global_preset(), duration=2.0, user_stop=0.8)
    timing = timeline(edit, geom)
    k = next(i for i, t in enumerate(timing.ts) if ramp(t, edit.glasses_fade) == 1)
    tau, t = timing.tau[k], timing.ts[k]
    first = int(np.floor(tau * geom.user_fps + 1))
    paths = {i: WORK / f"frames/v/{i:04d}.png" for i in (first, first + 1)}
    require(*paths.values())
    user = {i: cv2.imread(str(path)).astype(np.float32) for i, path in paths.items()}
    frame = FlowInterpolator(user, None, geom).user_at(tau)
    fade = GlassesFade(key_a, keys.u, edit.glasses_fade)
    aligned = fade.apply(frame, tau=tau, t=t)
    unaligned = cv2.inpaint(np.clip(frame + 0.5, 0, 255).astype(np.uint8), fade.mask,
                            4, cv2.INPAINT_TELEA)
    _, band = glasses_mask(key_a, keys.u.lmk106, keys.u.bbox, keys.u.head)
    band = band > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def energy(image):
        gray = cv2.cvtColor(np.clip(image + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        return float(blackhat[band & (blackhat > 14)].sum())

    aligned_energy, unaligned_energy = energy(aligned), energy(unaligned)
    print(f"moving frame {k}, black-hat energy aligned={aligned_energy:.0f}, "
          f"unaligned={unaligned_energy:.0f}, reduction={1 - aligned_energy / unaligned_energy:.1%}")
    assert aligned_energy < 0.92 * unaligned_energy
    np.testing.assert_array_equal(aligned[fade.aligned_mask == 0], frame[fade.aligned_mask == 0])


def test_short_dark_components_do_not_trigger_glasses():
    image = np.full((160, 200, 3), 200, np.uint8)
    cv2.rectangle(image, (70, 87), (81, 89), (0, 0, 0), -1)
    cv2.rectangle(image, (110, 87), (121, 89), (0, 0, 0), -1)
    points = np.zeros((106, 2), np.float32)
    for indices, center in ((slice(33, 43), (50, 70)), (slice(87, 97), (140, 70)),
                            (slice(43, 52), (50, 50)), (slice(97, 106), (140, 50))):
        angles = np.linspace(0, 2 * np.pi, len(points[indices]), endpoint=False)
        points[indices] = np.column_stack((center[0] + 7 * np.cos(angles),
                                           center[1] + 3 * np.sin(angles)))
    head = np.ones(image.shape[:2], np.float32)
    # The narrow box confirms a component survives the area filter. The wide
    # face box rejects the same short mark using the relative extent gate.
    narrow, _ = glasses_mask(image, points, np.array([65, 20, 85, 140]), head)
    wide, _ = glasses_mask(image, points, np.array([20, 20, 180, 140]), head)
    assert np.count_nonzero(narrow) >= 12
    assert not np.any(wide)


def test_global_preset_render(keys, key_a):
    golden = WORK / "trans_global"
    require(A, B, *(golden / f"{i:04d}.png" for i in (0, 24, 59)))
    # trans_global was rendered with the original two-second transition.
    edit = replace(PersonEdit.global_preset(), duration=2.0)
    frames = {}
    index = 0

    def capture(frame):
        nonlocal index
        if index in (0, 24, 59):
            frames[index] = frame
        index += 1

    meta = render_transition(A, B, keys, edit, on_frame=capture)
    assert index == 60
    assert meta["glasses_detected"] is True
    assert meta["glasses_mask_pixels"] > 0
    assert meta["glasses_fade"] == [0.22, 0.36]
    assert meta["bg_defocus_profile"] == {
        "bg_blur_in": [0.20, 0.32], "bg_blur_out": [0.46, 0.60],
    }
    expected = cv2.imread(str(golden / "0000.png"))
    assert cv2.PSNR(frames[0], expected) >= 45
    # B starts earlier in this preset, so its last frame shows later B footage than the golden film.
    # At t=1 only B's timing matters: the reference parameters with the same film_go must agree.
    rendered = []
    render_transition(A, B, keys, PersonEdit(film_go=edit.film_go), on_frame=rendered.append)
    assert cv2.PSNR(frames[59], rendered[-1]) >= 45

    # Project the original eye band through the same spatial warp into the
    # output frame, then compare only pixels sampling that source region.
    geom = SourceGeometry()
    mask, band = glasses_mask(key_a, keys.u.lmk106, keys.u.bbox, keys.u.head)
    assert meta["glasses_mask_pixels"] == cv2.countNonZero(mask)
    geometry = Geometry(keys, edit, geom)
    t = timeline(edit, geom).ts[24]
    warp = geometry.warp(np.eye(2, 3), ramp(t, edit.cam), ramp(t, edit.mu))
    maps = warp.maps(*geometry.full)
    projected = cv2.remap(mask & band, maps.ux, maps.uy, cv2.INTER_NEAREST) > 0
    expected = cv2.imread(str(golden / "0024.png"))
    assert np.count_nonzero(projected) > 0
    assert cv2.absdiff(frames[24], expected)[projected].mean() > 1
