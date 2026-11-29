"""Phone-portal renderer on synthetic clips with known geometry (no copyrighted footage).

World: a textured landscape with a "tower" (spire + shaft) against a flat sky.
A: the world drifting by a known translation, plus a striped green phone screen whose
   quad moves independently (hand sway).
B: a letterboxed, differently coloured copy of the world drifting by a known amount.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from matchcut_edit import media
from matchcut_edit.portal import anchor, camera, motion, portal_mask, screen
from matchcut_edit.portal.config import PortalConfig, PortalConfigError
from matchcut_edit.portal.timeline import boomerang, build_timeline, dedup_frames

from .conftest import make_video

W, H = 320, 180
N_A = 12
QUAD0 = np.array([[110.0, 70.0], [230.0, 73.0], [229.0, 135.0], [109.0, 132.0]])
A_BG_STEP = np.array([0.4, -0.3])   # px per frame
A_QUAD_STEP = np.array([0.7, 0.5])


def world(h, w, seed, sky=(175, 190, 210), ground=(105, 95, 85), tower=(225, 215, 200), tower_x=160):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    img[:] = sky
    hz = int(0.55 * h)
    tex = cv2.resize(rng.normal(0, 18, (h // 6, w // 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img[hz:] = np.array(ground, np.float32) + tex[hz:]
    for k in range(14):  # trees / buildings on the horizon: trackable texture
        x = int(rng.uniform(0, w))
        r = int(rng.uniform(6, 16))
        cv2.circle(img, (x, hz), r, tuple(float(v) for v in rng.uniform(40, 120, 3)), -1, cv2.LINE_AA)
    # tower: shaft + spire + dark belfry windows
    cv2.rectangle(img, (tower_x - 6, 28), (tower_x + 6, hz), tower, -1)
    cv2.fillConvexPoly(img, np.array([[tower_x - 6, 28], [tower_x + 6, 28], [tower_x, 10]], np.int32), tower,
                       cv2.LINE_AA)
    for dy in (34, 42):
        cv2.rectangle(img, (tower_x - 3, dy), (tower_x + 3, dy + 4), (70, 70, 80), -1)
    return img


def shift(img, d):
    M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def draw_screen(img, quad):
    h, w = img.shape[:2]
    sd = screen.polygon_sdf(quad, np.arange(w), np.arange(h))
    a = np.clip(0.5 - sd, 0, 1)[..., None]           # exact pixel coverage, pixel-centre convention
    bez = np.clip(6.5 - sd, 0, 1)[..., None]          # 6 px black bezel
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = (((xx + yy) // 9) % 2).astype(np.float32)
    green = np.stack([20 + 10 * stripes, 150 + 40 * stripes, 25 + 10 * stripes], -1)
    out = img * (1 - bez) + np.array([15, 15, 18], np.float32) * bez
    return out * (1 - a) + green * a


@pytest.fixture(scope="module")
def synth_portal(tmp_path_factory):
    d = tmp_path_factory.mktemp("portal")
    base = world(H, W, 7)
    A = [np.clip(draw_screen(shift(base, A_BG_STEP * k), QUAD0 + A_QUAD_STEP * k), 0, 255) for k in range(N_A)]
    A.insert(6, A[5].copy())  # a VFR-style duplicate that must be dropped
    bw, bh, bar = 260, 180, 20
    bworld = world(bh - 2 * bar, bw, 7, sky=(60, 120, 170), ground=(110, 90, 70), tower=(230, 220, 190), tower_x=100)
    B = []
    for k in range(48):
        f = np.zeros((bh, bw, 3), np.float32)
        f[bar:bh - bar] = shift(bworld, (1.0 * k, 0.0))
        B.append(f)
    return {"a": make_video(d / "a.mp4", A, fps=30), "b": make_video(d / "b.mp4", B, fps=30), "dir": d,
            "A": np.array(A), "B": np.array(B)}


def test_config_rejects_unknown_keys():
    with pytest.raises(PortalConfigError):
        PortalConfig.from_dict({"nope": 1})
    with pytest.raises(PortalConfigError):
        PortalConfig.from_dict({"audio_mode": "loud"})


def test_dedup_and_boomerang():
    fr = np.zeros((5, 4, 4, 3), np.uint8)
    for i in range(5):
        fr[i] = i * 20
    fr[3] = fr[2]
    out, dropped = dedup_frames(fr, 0.25)
    assert dropped == [3] and len(out) == 4
    seq = boomerang(4, 10, hold=1)
    assert seq == [0, 1, 2, 3, 3, 2, 1, 0, 0, 0]
    assert max(abs(a - b) for a, b in zip(seq, seq[1:])) <= 1


def test_timeline_phases():
    tl = build_timeline(37, 113, 30, 1.1, 1.5)
    assert len(tl) == 113
    assert [f.phase for f in tl].count("phone") == 33 and [f.phase for f in tl].count("push") == 45
    push = [f for f in tl if f.phase == "push"]
    assert push[-1].u == 1.0 and all(0 < f.u <= 1 for f in push)
    assert [f.j for f in tl] == list(range(113))
    with pytest.raises(ValueError):
        build_timeline(37, 50, 30, 1.1, 1.5)


def test_quad_tracking_subpixel(synth_portal):
    A = synth_portal["A"].astype(np.uint8)
    A = np.delete(A, 6, 0)
    q, info = screen.track_quad(A)
    assert all(d["ok"] for d in info)
    truth = np.array([QUAD0 + A_QUAD_STEP * k for k in range(N_A)])
    err = np.abs(q - truth)[1:-1].max()  # interior frames (smoothing is exact for linear motion)
    assert err < 0.35, err


def test_quad_matte_and_sdf():
    quad = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]])
    m = screen.quad_matte(quad, (60, 70), radius=0, inset=0, feather=1)
    assert abs(m.sum() - 40 * 30) < 40  # area within an edge pixel ring
    m2 = screen.quad_matte(quad, (60, 70), radius=0, inset=(-3, 0, 0, 0), feather=1)
    assert m2[8, 30] > 0.99 and m[8, 30] < 0.01  # top edge grown by 3 px only
    assert m2[25, 52] < 0.01
    sd = screen.polygon_sdf(quad, np.array([30.0]), np.array([0.0, 25.0]))
    assert np.allclose(sd[:, 0], [10.0, -15.0])


def test_background_motion_and_stabilisation(synth_portal):
    A = np.delete(synth_portal["A"].astype(np.uint8), 6, 0)
    q, _ = screen.track_quad(A)
    arm = [[0, 170], [5, 170], [5, 179], [0, 179]]
    S, info = motion.r1_background_motion(A, q, arm, (150, 6, 171, 60), quad_dilate=10)
    for k in (4, 8, 11):
        assert np.abs(S[k][:2, 2] - A_BG_STEP * k).max() < 0.5, (k, S[k][:2, 2])
        assert abs(np.hypot(S[k][0, 0], S[k][1, 0]) - 1) < 0.01
    B = synth_portal["B"].astype(np.uint8)
    G, ginfo = motion.m2_stabilization(B, 0, (88, 26, 113, 80), smooth_sigma=1.0)
    for j in (10, 25, 40):
        assert np.abs(G[j][:2, 2] - [-1.0 * j, 0]).max() < 0.5, (j, G[j][:2, 2])


def test_fit_similarity_recovers_known():
    H = anchor.similarity_from_anchor(0.8, 4.0, (10, 20), (100, 50))
    P = np.array([[0, 0], [30, 5], [12, 40], [50, 50]], np.float64)
    Q = (H[:2, :2] @ P.T).T + H[:2, 2]
    assert np.allclose(anchor.fit_similarity(P, Q), H, atol=1e-9)


def test_layer_transforms_end_exact():
    F = camera.letterbox_F((0, 125, 1040, 593), (1280, 720))
    assert np.allclose(F @ [0, 125, 1], [1280 / 1040 * 0.5 - 0.5, 72 + 1280 / 1040 * 0.5 - 0.5, 1])
    S = np.array([[1.001, -0.002, 3.0], [0.002, 1.001, -2.0], [0, 0, 1]])
    H0 = anchor.similarity_from_anchor(0.875, 0, (266.5, 175), (578.5, 159.2))
    G = np.array([[0.97, 0.01, -40], [-0.01, 0.97, -6], [0, 0, 1]])
    A_, M, Z = camera.layer_transforms(S, H0, G, 1.0, F, 0.0, (690, 297), (266.5, 175))
    assert np.allclose(M, A_) and np.allclose(Z, np.eye(3))
    A_, M, Z = camera.layer_transforms(S, H0, G, 0.0, F, 1.0, (690, 297), (266.5, 175))
    assert np.abs(M - F).max() < 1e-9
    assert np.allclose(Z @ A_, M)


def test_screen_lock_and_push_end_exact():
    quad = np.array([[537.0, 198.0], [843.0, 205.0], [841.0, 395.0], [535.0, 388.0]])
    Z = camera.screen_lock(quad, (1280, 720), 0.04)
    q = (Z[:2, :2] @ quad.T).T + Z[:2, 2]
    # levelled, centred, and larger than the frame on every side
    assert abs((q[1, 1] - q[0, 1]) + (q[2, 1] - q[3, 1])) < 1e-6
    assert np.allclose(q.mean(0), [639.5, 359.5])
    assert q[:, 0].min() < -20 and q[:, 0].max() > 1300 and q[:, 1].min() < 0 and q[:, 1].max() > 720
    F = camera.letterbox_F((0, 125, 1040, 593), (1280, 720))
    H0 = anchor.similarity_from_anchor(0.875, 0, (266.5, 175), (578.5, 159.2))
    bc = (519.5, 358.5)
    A_, M, Zt = camera.screen_push_transforms(np.eye(3), H0, np.eye(3), 1.0, F, 0.0, 0.0, quad, (1280, 720), bc)
    assert np.allclose(M, A_) and np.allclose(Zt, np.eye(3))  # phone stage: pure window alignment
    A_, M, Zt = camera.screen_push_transforms(np.eye(3), H0, np.eye(3), 0.0, F, 1.0, 1.0, quad, (1280, 720), bc)
    assert np.abs(M - F).max() < 1e-9
    # at the end B's whole picture lies inside the screen (it never spills past the bezel)
    rect = np.array([[-0.5, 124.5], [1039.5, 124.5], [1039.5, 592.5], [-0.5, 592.5]])
    r_out = (M[:2, :2] @ rect.T).T + M[:2, 2]
    assert all(screen.polygon_sdf(q, np.array([x]), np.array([y]))[0, 0] < 0 for x, y in r_out)


def test_dolly_transforms():
    quad = np.array([[537.0, 198.0], [843.0, 205.0], [841.0, 395.0], [535.0, 388.0]])
    F = camera.letterbox_F((0, 125, 1040, 593), (1280, 720))
    S = np.array([[1.001, -0.002, 3.0], [0.002, 1.001, -2.0], [0, 0, 1]])
    G = np.array([[0.97, 0.01, -40], [-0.01, 0.97, -6], [0, 0, 1]])
    H0 = anchor.similarity_from_anchor(0.875, 0, (266.5, 175), (578.5, 159.2))
    bc = (519.5, 358.5)
    A_, M, Zbg, Zfg = camera.dolly_transforms(S, H0, G, 1.0, F, 0.0, quad, (1280, 720), bc)
    assert np.allclose(Zbg, np.eye(3)) and np.allclose(Zfg, np.eye(3)) and np.allclose(M, A_)
    for z in (0.3, 0.7):  # B stays locked to the background camera for every z
        A_, M, Zbg, Zfg = camera.dolly_transforms(S, H0, G, 1.0, F, z, quad, (1280, 720), bc)
        assert np.allclose(M, Zbg @ A_)
        assert np.sqrt(np.linalg.det(Zfg[:2, :2])) > np.sqrt(np.linalg.det(Zbg[:2, :2]))  # parallax
    A_, M, Zbg, Zfg = camera.dolly_transforms(S, H0, G, 1.0, F, 1.0, quad, (1280, 720), bc)
    assert np.abs(M - F).max() < 1e-9
    assert np.allclose(Zfg, camera.screen_lock(quad, (1280, 720)))


def test_clean_mattes_returns_landmark_to_background():
    from matchcut_edit.portal import fgmatte

    H_, W_ = 120, 200
    quad = np.array([[60.0, 60.0], [140.0, 60.0], [140.0, 100.0], [60.0, 100.0]])
    raw = np.zeros((1, H_, W_), np.float32)
    raw[0, 55:105, 50:150] = 1.0      # phone + bezel
    raw[0, 20:55, 95:105] = 1.0       # a "spire" glued on top of the phone
    raw[0, 40:58, 60:75] = 1.0        # thumb
    frame = np.full((1, H_, W_, 3), 200, np.uint8)
    frame[0, 40:58, 60:75] = (210, 160, 150)  # skin
    m = fgmatte.clean_mattes(raw, quad[None], frame, [[50, 0, 150, 70]], np.zeros((1, 2)))
    assert m[0, 30, 100] < 0.05       # spire handed back to the background
    assert m[0, 45, 67] > 0.9         # thumb (skin) stays foreground
    assert m[0, 56, 100] > 0.9        # bezel just above the screen stays foreground
    assert m[0, 80, 100] == 1.0       # screen


def test_portal_alpha_endpoints():
    hw = (90, 160)
    quad = np.array([[60.0, 30.0], [100.0, 30.0], [100.0, 60.0], [60.0, 60.0]])
    rect = np.array([[-0.5, 10.0], [159.5, 10.0], [159.5, 80.0], [-0.5, 80.0]])
    dq, dr, inside = portal_mask.fields(quad, rect, hw)
    noise = portal_mask.noise_field(hw, 40, 0)
    a0 = portal_mask.portal_alpha(dq, dr, inside, 0.0, 30, 20, noise, 10)
    a1 = portal_mask.portal_alpha(dq, dr, inside, 1.0, 30, 0, noise, 10)
    ah = portal_mask.portal_alpha(dq, dr, inside, 0.5, 30, 20, noise, 10)
    assert a0.max() == 0 and a1.min() == 1
    assert ah[45, 80] == pytest.approx(1.0) and ah[45, 2] < 0.05  # open near the screen, closed at the far edge


@pytest.mark.parametrize("transition", ["dolly", "screen_push", "portal"])
def test_render_end_to_end(synth_portal, tmp_path, transition, monkeypatch):
    from matchcut_edit.portal import fgmatte

    def fake_mattes(clip, frames, fps, mad, cache_dir):  # no GPU server in tests
        out = np.zeros(frames.shape[:3], np.float32)
        for i, f in enumerate(frames):
            g = f.astype(np.int16)
            dark = (g.max(2) < 40) | ((g[..., 1] - np.maximum(g[..., 0], g[..., 2])) > 40)
            out[i] = cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        return out

    monkeypatch.setattr(fgmatte, "ensure_raw_mattes", fake_mattes)
    cfg = {
        "transition": transition, "a": synth_portal["a"], "b": synth_portal["b"], "size": [W, H], "phone_s": 0.4, "push_s": 0.6,
        "a_arm_poly": [[0, 170], [5, 170], [5, 179], [0, 179]], "a_spire_roi": [150, 6, 171, 60],
        "b_tower_roi": [88, 26, 113, 80], "b_smooth_sigma": 1.0,
        "anchor": {"scale": 1.0, "rot_deg": 0.0, "b_pt": [100, 50], "a_pt": [160, 30], "b_ref_frame": 0},
        "portal_feather_px": 20, "portal_falloff_px": 10, "portal_noise_amp_px": 8, "portal_noise_scale_px": 40,
        "audio_mode": "mute", "crf": 12,
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    from matchcut_edit.portal.render import render_portal

    rep = render_portal(PortalConfig.load(p), tmp_path / "out", log=lambda *a: None, debug=True)
    assert rep["a_dropped_duplicates"] == [6]
    assert rep["n_out"] == 48 and rep["output"]["n_frames"] == 48
    assert rep["end_M_minus_F_max"] < 1e-9
    assert rep["end_frame_vs_fullframe"]["max_abs"] <= 2
    assert isinstance(rep["a_uncovered_px_max"], int)  # uncovered A is faded to black, never smeared
    v = media.read_frames(str(tmp_path / "out" / "portal.mp4"), 30)
    # tail: letterbox bars are black, picture equals B placed by F
    F = np.array(rep["F"])
    bars = int(round(F[1, 2] + 0.5 - F[1, 1] * 0.5 + F[1, 1] * 20))  # first picture row in output
    # (2 rows of margin: yuv420 chroma bleeds across the picture/bar boundary in the encode)
    assert v[-1][: bars - 3].max() <= 6 and v[-1][-(bars - 3):].max() <= 6
    # frame 0: outside the screen it is A (up to codec noise)
    A0 = synth_portal["A"][0].astype(np.uint8)
    q0 = QUAD0
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.round(q0).astype(np.int32), 255)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    diff = np.abs(v[0].astype(int) - A0.astype(int))[m == 0]
    assert diff.mean() < 3.0
    assert (tmp_path / "out" / "debug" / "contact_sheet.jpg").exists()
