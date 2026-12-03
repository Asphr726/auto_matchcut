"""Unit tests for the morph renderer building blocks."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from matchcut_morph import background as BG
from matchcut_morph import compositor as CP
from matchcut_morph import config as MC
from matchcut_morph import correspondence as CR
from matchcut_morph import mesh as MS
from matchcut_morph.easing import Curve
from matchcut_morph.timing import build_overlap_timeline


# ---------------------------------------------------------------- easing / config
def test_curves_respect_windows_and_bounds():
    c = Curve(0.2, 0.6, "smoothstep")
    u = np.linspace(0, 1, 101)
    v = c(u)
    assert v.min() == 0.0 and v.max() == 1.0
    assert np.all(v[u <= 0.2] == 0) and np.all(v[u >= 0.6] == 1)
    assert np.all(np.diff(v) >= -1e-12)
    with pytest.raises(MC.ConfigError):
        Curve(0.6, 0.6).validate("x")
    with pytest.raises(MC.ConfigError):
        Curve(0.0, 1.2).validate("x")
    with pytest.raises(MC.ConfigError):
        Curve(0.0, 1.0, "bounce").validate("x")


def _cfg(**edit):
    return MC.from_dict({"video_a": "a.mp4", "video_b": "b.mp4", "anchor_time_b_s": 1.0, "edit": edit},
                        check_files=False)


def test_config_presets_overrides_and_strictness():
    assert _cfg().edit.morph_duration_s == 0.8 and _cfg().edit.background_mode == "short_dissolve"
    p = _cfg(preset="portal")
    assert p.edit.background_mode == "object_reveal"
    assert _cfg(preset="portal", background_mode="snap").edit.background_mode == "snap"
    assert _cfg(shape_curve={"start": 0.1, "end": 0.7}).edit.shape_curve.end == 0.7
    for bad in ({"typo_key": 1}, {"preset": "nope"}, {"morph_duration_s": 0}, {"rate_a": 2.0},
                {"background_mode": "wipe"}, {"texture_curve": {"start": 0.9, "end": 0.1}},
                {"output_width": 641, "output_height": 360}, {"audio_mode": "music"}):
        with pytest.raises(MC.ConfigError):
            _cfg(**bad)
    with pytest.raises(MC.ConfigError):
        MC.from_dict({"video_a": "a", "video_b": "b"}, check_files=False)  # anchor_time_b_s is required
    with pytest.raises(MC.ConfigError):
        MC.from_dict({"video_a": "a", "video_b": "b", "anchor_time_b_s": 1, "landmarks": {"a": [[0.1, 0.1]], "b": []}},
                     check_files=False)


# ---------------------------------------------------------------- timing
def test_timeline_synchronous_no_duplicates():
    e = _cfg(morph_duration_s=0.5, pre_a_s=1.0, post_b_s=1.0).edit
    tl = build_overlap_timeline(24, 100, 200, 99, 80, e)
    assert tl.n == 13 and tl.a_idx[-1] == 99 and tl.b_idx[-1] == 80          # both anchors on the last frame
    assert np.all(np.diff(tl.a_idx) == 1) and np.all(np.diff(tl.b_idx) == 1)  # both play, nothing frozen
    assert tl.pure_a[-1] == tl.a_idx[0] - 1 and tl.pure_b[0] == tl.b_idx[-1] + 1  # no endpoint shown twice
    assert len(tl.pure_a) == 24 and len(tl.pure_b) == 24
    assert tl.total_frames == 24 + 13 + 24


def test_timeline_shortens_at_shot_boundary_and_falls_back():
    e = _cfg(morph_duration_s=0.5).edit
    tl = build_overlap_timeline(24, 100, 200, 99, 80, e, shot_b=(74, 200))
    assert tl.shortened and tl.n == 7 and tl.b_idx[0] == 74 and tl.fallback is None
    tl = build_overlap_timeline(24, 100, 200, 99, 80, e, shot_b=(79, 200))
    assert tl.fallback == "aligned_hard_cut"


# ---------------------------------------------------------------- correspondence
def _shape(n=400, bump=0.25, cx=0.0, cy=0.0, s=1.0, phase=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    r = 1 + bump * np.cos(3 * t)
    return np.stack([cx + s * r * np.cos(t), cy + s * r * np.sin(t)], 1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shift", [0, 37, 211])
def test_contour_matching_cyclic_and_reversed(reverse, shift):
    A = CR.canonical_contour(_shape())
    Bin = _shape(cx=0.3, s=1.4)            # same shape, translated + scaled
    Bin = np.roll(Bin, shift, 0)
    if reverse:
        Bin = Bin[::-1]
    B = CR.canonical_contour(Bin)
    n, ratio = 64, 4
    Ar = CR.resample_closed(A, n, start_angle_from=np.zeros(2))
    Bd = CR.resample_closed(B, n * ratio, start_angle_from=np.array([0.3, 0.0]))
    j, st = CR.match_contours(CR.normalise(Ar, Ar.mean(0), 1.0), CR.normalise(Bd, Bd.mean(0), 1.4), ratio)
    assert CR.is_monotone_cyclic(j, len(Bd))
    # matched points are the same geometric points of the shape
    ang_a = np.arctan2(Ar[:, 1], Ar[:, 0])
    ang_b = np.arctan2(Bd[j, 1], Bd[j, 0] - 0.3)
    err = np.abs((ang_a - ang_b + np.pi) % (2 * np.pi) - np.pi)
    assert err.max() < np.deg2rad(4)


def _disc(size, c, r):
    m = np.zeros(size[::-1], np.float32)
    cv2.circle(m, c, r, 1.0, -1, cv2.LINE_AA)
    return m


def test_anchor_landmarks_structured_for_star_convex():
    ma = _disc((320, 180), (100, 90), 50)
    mb = np.zeros((180, 320), np.float32)
    cv2.ellipse(mb, (210, 80), (60, 35), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    ls = CR.match_anchor_landmarks(ma, mb, n=32, rings=(0.5,), outer_px=5)
    assert ls.star and ls.tris is not None and ls.stats["monotone"]
    assert ls.n == 1 + 32 * 3
    mesh = MS.build_fixed_mesh(ls.pa, ls.pb, ls.tris)
    v = MS.validate(mesh, ls.pa, ls.pb, 0.5 * (ls.pa + ls.pb))
    assert v["ok"], v


# ---------------------------------------------------------------- mesh
def _grid_mesh():
    xs, ys = np.meshgrid(np.linspace(20, 140, 5), np.linspace(20, 100, 4))
    P = np.stack([xs.ravel(), ys.ravel()], 1)
    return MS.build_fixed_mesh(P, P), P


def test_mesh_identity_and_affine_warp():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 1, (120, 160, 3)).astype(np.float32), (0, 0), 2)
    mesh, P = _grid_mesh()
    out, valid = MS.warp_image(mesh, img, P, P)
    inner = (slice(25, 95), slice(25, 135))
    assert np.abs(out[inner] - img[inner]).max() < 1e-4 and valid[inner].min() == 1
    A = np.array([[0.9, 0.1, 6.0], [-0.05, 1.05, 3.0]])
    Q = P @ A[:, :2].T + A[:, 2]
    ids, bbox = MS.raster_ids(mesh, Q, (120, 160))
    out, _ = MS.warp_image(mesh, img, P, Q, (ids, bbox))
    ref = cv2.warpAffine(img, A, (160, 120), flags=cv2.INTER_LINEAR)
    dom = np.zeros((120, 160), np.uint8)
    dom[bbox[1]:bbox[3], bbox[0]:bbox[2]] = ids >= 0
    dom = cv2.erode(dom, np.ones((5, 5), np.uint8)).astype(bool)   # away from the mesh boundary
    assert dom.sum() > 5000
    assert np.abs(out[dom] - ref[dom]).max() < 2e-3


def test_mesh_detects_inverted_and_degenerate_and_out_of_domain():
    mesh, P = _grid_mesh()
    assert MS.validate(mesh, P)["ok"]
    Q = P.copy()
    Q[6] = Q[8] + [5, 0]               # drag an interior vertex across its neighbours -> folds
    v = MS.validate(mesh, Q)
    assert not v["ok"] and v["inverted"] > 0
    D = P.copy()
    D[6] = D[7] + [0.01, 0.0]          # collapse -> degenerate
    assert not MS.validate(mesh, D)["ok"]
    # source geometry partially outside the image: those destination pixels are invalid
    img = np.ones((120, 160, 3), np.float32)
    S = P + [100, 0]
    _, valid = MS.warp_image(mesh, img, S, P)
    assert valid[50, 30] == 1 and valid[50, 130] == 0


# ---------------------------------------------------------------- compositing
def test_premultiplied_unmixing_reproduces_source_without_halo():
    H, W = 60, 80
    bg = np.full((H, W, 3), 0.8, np.float32)
    fg = np.zeros((H, W, 3), np.float32)
    fg[..., 0] = 0.05                                       # dark subject on bright background
    a = cv2.GaussianBlur(_disc((W, H), (40, 30), 15), (0, 0), 3)
    I = a[..., None] * fg + (1 - a[..., None]) * bg          # soft anti-aliased edge
    Q = CP.premultiply(I, a, bg)
    assert np.allclose(CP.composite(Q, a, bg), I, atol=1e-6)  # endpoint exact by construction
    # over a NEW background the soft edge must not keep the old bright background (no halo)
    new_bg = np.zeros((H, W, 3), np.float32)
    out = CP.composite(Q, a, new_bg)
    ring = (a > 0.05) & (a < 0.6)
    assert out[ring].max() < 0.06
    naive = CP.composite(I * a[..., None], a, new_bg)       # naive premultiply keeps the halo
    assert naive[ring].max() > 0.2


def test_blend_uses_valid_layer_alone():
    Qa = np.full((4, 4, 3), 0.5, np.float32)
    Qb = np.zeros_like(Qa)
    ma = np.ones((4, 4), np.float32)
    mb = np.ones((4, 4), np.float32)
    va = np.ones((4, 4), np.float32)
    vb = np.zeros((4, 4), np.float32)
    Q, m = CP.blend_layers(Qa, ma, va, Qb, mb, vb, 0.7)
    assert np.allclose(Q, 0.5) and np.allclose(m, 1.0)


def test_srgb_roundtrip():
    x = np.arange(256, dtype=np.uint8)
    assert np.array_equal(CP.linear_to_srgb(CP.srgb_to_linear(x)), x)


# ---------------------------------------------------------------- background modes
def test_reveal_endpoints_and_monotone_expansion():
    seed = _disc((200, 120), (90, 60), 25)
    d = BG.reveal_field(seed)
    edge = 15.0
    r0, r1 = BG.reveal_radius_range(d, edge)
    assert BG.reveal_alpha(d, r0, edge).max() == 0.0
    assert BG.reveal_alpha(d, r1, edge).min() == 1.0
    prev = None
    for u in np.linspace(0, 1, 30):
        R = BG.reveal_alpha(d, r0 + (r1 - r0) * Curve(0.3, 0.9)(u), edge)
        if prev is not None:
            assert (R >= prev - 1e-6).all()
        prev = R
    # starts from the object: inside pixels are revealed before far-away ones
    R = BG.reveal_alpha(d, r0 + 0.3 * (r1 - r0), edge)
    assert R[60, 90] >= R[5, 195]


def test_snap_weights():
    u = np.linspace(0, 1, 11)
    w = BG.snap_weights(u, 0.5, 0)
    assert list(w) == [0] * 5 + [1] * 6
    w = BG.snap_weights(u, 0.5, 2)
    assert w[0] == 0 and w[-1] == 1 and np.all(np.diff(w) >= 0) and 0 < w[5] < 1


# ---------------------------------------------------------------- regression tests from the code review
def test_timeline_half_integer_offset_has_no_repeats():
    e = _cfg(overlap_anchor_fraction=0.5).edit                       # N=20 -> r*(N-1)=9.5
    tl = build_overlap_timeline(24, 200, 200, 100, 100, e)
    assert np.all(np.diff(tl.a_idx) == 1) and np.all(np.diff(tl.b_idx) == 1)
    assert 100 in tl.a_idx and not tl.warnings


def test_tps_identity_map_has_no_offset():
    rng = np.random.default_rng(1)
    pts = rng.uniform(20, 140, (30, 2))
    sup = np.zeros((160, 160), bool)
    sup[30:130, 30:130] = True
    mx, my, _, bbox, ok = MS.tps_maps(pts, pts, (160, 160), sup, (0, 0, 160, 160))
    yy, xx = np.mgrid[0:160, 0:160]
    assert ok and np.abs(mx[sup] - xx[sup]).max() < 0.05 and np.abs(my[sup] - yy[sup]).max() < 0.05


def test_blend_weights_continuous_in_c():
    Qa = np.zeros((2, 2, 3), np.float32)
    Qb = np.ones((2, 2, 3), np.float32)
    ones = np.ones((2, 2), np.float32)
    zeros = np.zeros((2, 2), np.float32)
    _, m0 = CP.blend_layers(Qa, ones, zeros, Qb, ones, ones, 0.0)      # only B valid
    _, m1 = CP.blend_layers(Qa, ones, zeros, Qb, ones, ones, 1e-3)
    assert np.allclose(m0, m1)


def test_snap_ramp_stays_inside_transition():
    u = np.linspace(0, 1, 20)
    for sf in (0.0, 0.5, 0.97, 1.0):
        w = BG.snap_weights(u, sf, 2)
        assert w[0] == 0 and w[-2] == 1 and np.all(np.diff(w) >= 0)
        assert ((w > 0) & (w < 1)).sum() == 2


def test_mask_loader_encodings(tmp_path):
    from matchcut_morph import masks as MK

    m = np.zeros((90, 160), np.uint8)
    cv2.circle(m, (80, 45), 20, 255, -1)
    rgba = np.dstack([m, m, m, np.full_like(m, 255)])                 # opaque alpha: use the colour
    cv2.imwrite(str(tmp_path / "rgba.png"), rgba)
    a = MK.load_mask(str(tmp_path / "rgba.png"), (160, 90))
    assert 0.05 < (a > 0.5).mean() < 0.15
    np.save(tmp_path / "f.npy", (m > 0).astype(np.float32))           # float in [0, 1]
    assert np.allclose(MK.load_mask(str(tmp_path / "f.npy"), (160, 90)), (m > 0))
    np.save(tmp_path / "bad.npy", np.zeros(10))
    with pytest.raises(MK.MaskError):
        MK.load_mask(str(tmp_path / "bad.npy"), (160, 90))
    with pytest.raises(MK.MaskError):
        MK.check_usable(np.ones((90, 160), np.float32), "full")


def test_rotation_alignment_keeps_coverage():
    from matchcut_morph import geometry as G
    from matchcut_morph import alignment as AL

    sa = AL.SubjectStats((150.0, 90.0), 3000.0, 3000 ** 0.5, 0.0, 2.0)
    sb = AL.SubjectStats((170.0, 80.0), 3000.0, 3000 ** 0.5, np.deg2rad(5), 2.0)
    e = _cfg(rotation_align=True).edit
    al = AL.align_subjects(sa, sb, (320, 180), AL.source_domain(G.identity(), (320, 180)), e)
    assert G.corners_covered(al.R, (320, 180), (320, 180), tol_px=0.5)


def test_delaunay_mesh_valid_in_both_anchor_geometries():
    W, H = 320, 180
    crescent = _disc((W, H), (110, 90), 55) * (1 - _disc((W, H), (135, 80), 45))
    disc = _disc((W, H), (210, 90), 50)
    ls = CR.match_anchor_landmarks(crescent, disc, n=48, rings=(0.5,), outer_px=4)
    assert not ls.star
    k = np.ones((15, 15), np.uint8)
    mesh = MS.build_fixed_mesh(ls.pa, ls.pb, ls.tris, cv2.dilate((crescent > 0.5).astype(np.uint8), k),
                               cv2.dilate((disc > 0.5).astype(np.uint8), k))
    assert mesh.n_tris > 0 and MS.validate(mesh, ls.pa)["ok"] and MS.validate(mesh, ls.pb)["ok"]


def test_spec_example_fields_accepted():
    c = MC.from_dict({"video_a": "a", "video_b": "b", "anchor_time_b_s": 1.0, "match_type": "shape",
                      "anchor_a": {"bbox_xyxy_norm": [0.2, 0.2, 0.5, 0.6]}, "anchor_b": {"bbox_xyxy_norm": [0.5, 0.1, 0.8, 0.5]},
                      "edit": {"transition": "object_morph", "foreground_warp": "piecewise_affine"}}, check_files=False)
    assert c.edit.transition == "object_morph"
    with pytest.raises(MC.ConfigError):
        _cfg(transition="crossfade")


def test_larger_b_subject_is_brought_to_a_using_push_slack():
    from matchcut_morph import geometry as G
    from matchcut_morph import alignment as AL

    sa = AL.SubjectStats((100.0, 100.0), 2500.0, 50.0, 0.0, 1.0)   # small A subject, left
    sb = AL.SubjectStats((200.0, 80.0), 3600.0, 60.0, 0.0, 1.0)    # larger B subject, right
    al = AL.align_subjects(sa, sb, (320, 180), AL.source_domain(G.identity(), (320, 180)), _cfg().edit)
    # without the pivot/extra-zoom search B (scale 1) cannot move and A only zooms about itself: ~100 px
    assert al.push_a > 1.0 and al.residual_offset_px < 75.0
    assert G.corners_covered(al.Z_a, (320, 180), (320, 180)) and G.corners_covered(al.R, (320, 180), (320, 180))
