import math

import numpy as np

from matchcut_edit import geometry as G
from matchcut_edit.alignment import Aligner, AlignBounds, FrameFeats
from matchcut_edit.camera_path import check_monotone, release_path


def test_compose_invert_decompose_roundtrip():
    M = G.similarity(math.log(1.2), math.radians(5), 13, -7)
    assert np.allclose(G.compose(M, G.invert(M)), G.identity())
    ls, th, tx, ty = G.decompose(M)
    assert abs(math.exp(ls) - 1.2) < 1e-9 and abs(math.degrees(th) - 5) < 1e-9 and (tx, ty) == (13, -7)
    assert G.is_similarity(M)


def test_cover_fit_covers_and_keeps_aspect():
    M = G.cover_fit((854, 364), (1280, 720))
    assert G.corners_covered(M, (854, 364), (1280, 720))
    assert G.is_similarity(M)
    assert G.uncovered_fraction(M, (854, 364), (1280, 720)) == 0.0


def test_min_cover_zoom():
    M = G.compose(G.similarity(0, 0, 50, 0), G.cover_fit((320, 180), (320, 180)))
    z = G.min_cover_zoom(M, (320, 180), (320, 180))
    assert 1.0 < z < 2.0
    Z = G.compose(G.similarity_about((160, 90), math.log(z)), M)
    assert G.corners_covered(Z, (320, 180), (320, 180))


def _box_feats(box, wh, aligner, side):
    """FrameFeats whose only content is a filled box mask (and matching structure maps)."""
    import cv2

    w, h = wh
    m = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = box
    m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    sm = np.stack([cv2.GaussianBlur(np.abs(cv2.Sobel(m, cv2.CV_32F, 1, 0)), (0, 0), 1.5),
                   cv2.GaussianBlur(np.abs(cv2.Sobel(m, cv2.CV_32F, 0, 1)), (0, 0), 1.5)])
    if side == "a":
        return FrameFeats(smaps=sm, to_canvas=G.similarity(-math.log(aligner.c)), wh=wh, mask=m)
    return FrameFeats(smaps=sm, to_canvas=G.cover_fit(wh, (aligner.W, aligner.H)), wh=wh, mask=m)


def test_identity_for_identical_boxes():
    al = Aligner((320, 180), 1.0, AlignBounds())
    box = (0.3, 0.3, 0.6, 0.7)
    fa = _box_feats(box, (320, 180), al, "a")
    fb = _box_feats(box, (320, 180), al, "b")
    r = al.estimate_mask(fa, fb)
    ls, th, tx, ty = G.decompose(r.R)
    assert abs(ls) < 1e-6 and abs(th) < 1e-6 and abs(tx) < 1e-6 and abs(ty) < 1e-6


def test_mask_alignment_translation_and_scale():
    al = Aligner((320, 180), 1.0, AlignBounds())
    fa = _box_feats((0.30, 0.30, 0.50, 0.70), (320, 180), al, "a")
    fb = _box_feats((0.50, 0.25, 0.60, 0.45), (320, 180), al, "b")  # half size, elsewhere
    r = al.estimate_mask(fa, fb)
    # B's box centre maps onto A's box centre, scale ~2 (sqrt of area ratio)
    cb = np.array([0.55 * 320, 0.35 * 180])
    ca = np.array([0.40 * 320, 0.50 * 180])
    assert np.linalg.norm(G.apply(r.R, [cb])[0] - ca) < 2.0
    assert abs(math.exp(G.decompose(r.R)[0]) - 2.0) < 0.04


def test_release_path_endpoints_monotone_and_covered():
    canvas = (320, 180)
    base = G.cover_fit((427, 180), canvas)  # wider B -> horizontal slack
    R = G.compose(G.similarity(0, 0, -30, 0), G.similarity_about((160, 90), math.log(1.15), math.radians(3)))
    Rs, log = release_path(R, 40, 6, 24, base, (427, 180), canvas, pivot_canvas=(160, 90))
    assert np.allclose(Rs[0], R, atol=1e-6) or log["extra_zoom"][0] > 1.0
    assert np.allclose(Rs[-1], G.identity(), atol=1e-9)
    for Rk in Rs:
        assert G.corners_covered(G.compose(Rk, base), (427, 180), canvas, tol_px=1.0)
    w = np.asarray(log["weight_native"])
    assert (w[:6] == 0).all() and (np.diff(w) >= -1e-12).all() and w[-1] == 1.0
    pivot_src = G.apply(G.invert(R), [(160, 90)])[0]
    assert check_monotone(Rs, pivot_src)


def test_interpolation_is_similarity():
    M0 = G.similarity(math.log(1.2), 0.1, 10, 5)
    for w in np.linspace(0, 1, 7):
        Mi = G.interpolate_about(M0, G.identity(), w, (100, 50))
        assert G.is_similarity(Mi)


def test_apply_crop_shapes():
    from matchcut_edit.framing import apply_crop

    box = (0.0, 0.25, 1.0, 0.75)
    assert apply_crop(np.zeros((40, 80)), box).shape == (20, 80)
    assert apply_crop(np.zeros((40, 80, 3)), box).shape == (20, 80, 3)
    assert apply_crop(np.zeros((5, 40, 80)), box).shape == (5, 20, 80)       # mask stack
    assert apply_crop(np.zeros((5, 40, 80, 3)), box).shape == (5, 20, 80, 3)  # frame stack
