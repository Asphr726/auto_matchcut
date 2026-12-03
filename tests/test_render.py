"""Integration tests for the morph renderer on synthetic pairs."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from matchcut_morph import media
from matchcut_morph import config as MC
from matchcut_morph import masks as MK
from matchcut_morph import renderer as R
from . import synthetic as S

SIZE = (320, 180)
FAST = {"plate_window_s": 0.5, "pre_a_s": 0.5, "post_b_s": 0.75}


def _pair(tmp_path_factory, name, ka, kb, **kw):
    d = tmp_path_factory.mktemp(name)
    return S.write_pair(str(d), ka, kb, n_a=40, n_b=60, anchor_b=30, size=SIZE, edit=dict(FAST), pair_id=name, **kw)


@pytest.fixture(scope="module")
def disc_pair(tmp_path_factory):
    cfg = _pair(tmp_path_factory, "cup_moon", "cup", "moon")
    out = tmp_path_factory.mktemp("cup_moon_out")
    rep = R.render_morph_pair(MC.from_dict(cfg), str(out))
    return cfg, rep, out


def _frames(path, fps):
    return media.read_frames(str(path), fps).astype(np.float32)


def test_all_outputs_and_ffprobe(disc_pair):
    cfg, rep, out = disc_pair
    for f in ("morph.mp4", "aligned_hard_cut.mp4", "background_dissolve.mp4", "background_snap.mp4",
              "object_reveal.mp4", "full_dissolve.mp4", "contact_sheet.png", "correspondences.png",
              "masks_preview.mp4", "report.json", "report.md", "config_resolved.json"):
        assert (out / f).exists(), f
    tl = rep["timeline"]
    for name, info in rep["outputs"].items():
        assert info["yuv420p"] and info["codec"] == "h264", name
        assert (info["width"], info["height"]) == SIZE
        if name != "masks_preview.mp4":
            assert info["n_frames"] == tl["total_frames"] and abs(info["fps"] - 24) < 1e-6, name
    for v in ("morph", "short_dissolve", "snap", "object_reveal"):
        assert rep["variants"][v]["status"] == "ok", rep["variants"][v]
    assert rep["foreground_mode"] == "object_morph"
    json.loads((out / "report.json").read_text())


def test_endpoints_continuous_and_videos_keep_moving(disc_pair):
    cfg, rep, out = disc_pair
    tl = rep["timeline"]
    npa, n = len(tl["pure_a"]), tl["n"]
    fr = _frames(out / "morph.mp4", 24)
    hc = _frames(out / "aligned_hard_cut.mp4", 24)
    # transition frame 0 == aligned A (the hard cut shows the same A frame there), last == aligned B
    assert np.abs(fr[npa] - hc[npa]).mean() < 1.5
    rel = _frames(out / "background_dissolve.mp4", 24)
    assert np.abs(fr[npa + n - 1] - rel[npa + n - 1]).mean() < 1e-6
    # no frozen / duplicated frames anywhere around the overlap
    d = [np.abs(fr[i] - fr[i - 1]).mean() for i in range(npa - 2, npa + n + 3)]
    assert min(d) > 0.05, d
    # continuity at the seams: the jump into / out of the overlap is not larger than the motion inside A
    motion_a = np.median([np.abs(fr[i] - fr[i - 1]).mean() for i in range(2, npa)])
    assert np.abs(fr[npa] - fr[npa - 1]).mean() < 3 * motion_a + 1.0
    assert np.abs(fr[npa + n] - fr[npa + n - 1]).mean() < 3 * motion_a + 1.0


def test_endpoint_exact_without_guard(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    c = dict(cfg)
    c["edit"] = {**FAST, "endpoint_guard": 0.0}
    out = tmp_path_factory.mktemp("noguard")
    rep = R.render_morph_pair(MC.from_dict(c), str(out), variants=["short_dissolve", "aligned_hard_cut"])
    tl = rep["timeline"]
    npa, n = len(tl["pure_a"]), tl["n"]
    fr = _frames(out / "morph.mp4", 24)
    hc = _frames(out / "aligned_hard_cut.mp4", 24)
    assert np.abs(fr[npa] - hc[npa]).mean() < 1.5          # u=0 reproduces aligned A by construction


def test_no_double_object_and_clean_background(tmp_path_factory, disc_pair):
    """Late in the overlap (shape/texture/background done) the region where A's subject was
    shows B's world, not a leftover A subject. (No A push-in, so the subjects start apart.)"""
    cfg, _, _ = disc_pair
    c = {**cfg, "edit": {**FAST, "max_push_in": 1.0}}
    out = tmp_path_factory.mktemp("nodouble")
    rep = R.render_morph_pair(MC.from_dict(c), str(out), variants=["short_dissolve"])
    tl = rep["timeline"]
    npa, n = len(tl["pure_a"]), tl["n"]
    k = max(i for i, u in enumerate(tl["u"]) if u < 0.93)
    fr = _frames(out / "morph.mp4", 24)[npa + k]
    gt_a = np.load(cfg["mask_a"].replace("mask_a.png", "gt_masks_a.npz"))["masks"]
    gt_b = np.load(cfg["mask_b"].replace("mask_b.png", "gt_masks_b.npz"))["masks"]
    C_a = np.asarray(rep["alignment"]["Z_a"])
    C_b = np.asarray(rep["alignment"]["R_b"])
    ma = cv2.warpAffine(gt_a[tl["a_idx"][k]].astype(np.float32) / 255, C_a[:2], SIZE) > 0.5
    mb = cv2.warpAffine(gt_b[tl["b_idx"][k]].astype(np.float32) / 255, C_b[:2], SIZE) > 0.5
    region = ma & ~cv2.dilate(mb.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert region.sum() > 200
    hc_b = _frames(out / "morph.mp4", 24)[npa + n]  # first pure-B frame (B's world; the only variant)
    cup_color = np.array([200, 150, 100])  # coffee/rim colours are bright/warm, space is dark
    assert fr[region].mean() < 80, fr[region].mean()
    assert np.abs(fr[region].mean(0) - hc_b[region].mean(0)).max() < 25


def test_intermediate_silhouette_between_shapes(tmp_path_factory):
    cfg = _pair(tmp_path_factory, "ell_circ", "ellipse", "circle")
    out = tmp_path_factory.mktemp("ell_circ_out")
    ctx = R.Ctx(cfg=MC.from_dict(cfg), out=out, fps=0, canvas=(0, 0))
    R._load_inputs(ctx)
    ma, mb = R._align(ctx)
    R._windows(ctx)
    R._analyse(ctx, ma, mb)
    R._decide(ctx)
    R._prepass(ctx)
    assert ctx.fg_mode == "object_morph"
    tl = ctx.tl
    area = [float((m.astype(np.float32) > 0.5).sum()) for m in ctx._ms]
    a0, a1 = area[0], area[-1]
    mid = area[len(area) // 2]
    assert min(a0, a1) * 0.9 <= mid <= max(a0, a1) * 1.1
    # landmarks move within each clip during the overlap (both videos keep playing)
    pa0, pa1 = ctx.tr_a.at(tl.a_idx[0]), ctx.tr_a.at(tl.a_idx[-1])
    pb0, pb1 = ctx.tr_b.at(tl.b_idx[0]), ctx.tr_b.at(tl.b_idx[-1])
    assert np.linalg.norm(pa1 - pa0, axis=1).mean() > 5 and np.linalg.norm(pb1 - pb0, axis=1).mean() > 3
    # tracked masks agree with ground truth
    gt = np.load(cfg["mask_a"].replace("mask_a.png", "gt_masks_a.npz"))["masks"]
    for p, i in enumerate(ctx.win_a):
        g = R._src_mask_to_canvas(gt[i] / 255.0, ctx.C_a, ctx.canvas)
        assert MK.iou(g, ctx.ma[p]) > 0.95


# ---------------------------------------------------------------- fallbacks (deterministic, reported)
def _render(tmp_path_factory, cfg, name, variants=None):
    out = tmp_path_factory.mktemp(name)
    return R.render_morph_pair(MC.from_dict(cfg), str(out), variants=variants), out


def test_missing_mask_falls_back_to_hard_cut(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    c = {**cfg, "mask_b": None}
    rep, out = _render(tmp_path_factory, c, "nomask")
    assert rep["pair_fallback"] == "hard_cut"
    assert rep["variants"]["morph"]["status"] == "failed"
    assert rep["variants"]["morph"]["rendered_as"] == "hard_cut"
    assert (out / "morph.mp4").exists()


def test_topology_mismatch_uses_rigid_dissolve(tmp_path_factory):
    cfg = _pair(tmp_path_factory, "blobs", "blobs", "circle")
    cfg["edit"]["max_visible_hole_frac"] = 1.0
    rep, _ = _render(tmp_path_factory, cfg, "blobs_out", ["short_dissolve"])
    assert rep["foreground_mode"] == "aligned_subject_dissolve"
    assert rep["variants"]["morph"]["status"] == "degraded"
    assert any("topology" in r for r in rep["fallback_reasons"])


def test_background_hole_falls_back_to_full_dissolve(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    c = {**cfg, "edit": {**FAST, "max_visible_hole_frac": 0.0}}
    rep, _ = _render(tmp_path_factory, c, "hole", ["short_dissolve"])
    v = rep["variants"]["morph"]
    assert v["status"] == "degraded" and v["rendered_as"] == "full_dissolve"


def test_short_clip_falls_back(tmp_path_factory):
    d = tmp_path_factory.mktemp("short")
    cfg = S.write_pair(str(d), "cup", "moon", n_a=40, n_b=60, anchor_b=1, size=SIZE, edit=dict(FAST))
    rep, _ = _render(tmp_path_factory, cfg, "short_out", ["short_dissolve", "aligned_hard_cut"])
    assert rep["pair_fallback"] == "aligned_hard_cut"
    assert rep["variants"]["morph"]["status"] == "failed"


def test_unsafe_zoom_is_clamped_and_reported(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    c = {**cfg, "edit": {**FAST, "max_push_in": 1.0}}
    rep, _ = _render(tmp_path_factory, c, "zoom", ["short_dissolve"])
    assert rep["alignment"]["push_a"] == 1.0
    assert any("clamped" in n for n in rep["alignment"]["notes"])
    assert rep["variants"]["morph"]["status"] in ("ok", "degraded")


def test_failed_tracking_is_reported(tmp_path_factory):
    """B is temporally incoherent noise: tracking confidence collapses -> rigid fallback."""
    d = tmp_path_factory.mktemp("noise")
    cfg = S.write_pair(str(d), "cup", "moon", n_a=40, n_b=60, anchor_b=30, size=SIZE, edit=dict(FAST))
    rng = np.random.default_rng(0)
    with media.VideoWriter(str(d / "b.mp4"), SIZE, 24, crf=10, preset="veryfast") as wr:
        for _ in range(60):
            f = rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
            wr.write(cv2.GaussianBlur(f, (0, 0), 1.5))
    cfg["edit"]["min_track_confidence"] = 0.6
    cfg["edit"]["max_visible_hole_frac"] = 1.0
    rep, _ = _render(tmp_path_factory, cfg, "noise_out", ["short_dissolve"])
    assert any("unstable tracks" in r for r in rep["fallback_reasons"])
    assert rep["foreground_mode"] == "aligned_subject_dissolve"
    assert rep["variants"]["morph"]["status"] == "degraded"


def test_hard_cut_shows_b_when_b_anchor_is_last_frame(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    c = {**cfg, "anchor_time_b_s": 59 / 24, "mask_a": None}
    rep, out = _render(tmp_path_factory, c, "lastb", ["short_dissolve", "aligned_hard_cut"])
    assert rep["timeline"]["pure_b"] == []
    fr = _frames(out / "morph.mp4", 24)
    assert fr[-1].mean() < 70 and fr[0].mean() > 90       # ends in B's dark space world, starts in A's cafe


def test_external_mask_sequence_is_gated(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    gt = np.load(cfg["mask_b"].replace("mask_b.png", "gt_masks_b.npz"))
    masks = gt["masks"].copy()
    masks[20:26] = 0                                     # "SAM 2 lost the object" inside the overlap
    p = str(tmp_path_factory.mktemp("seq") / "seq_b.npz")
    np.savez_compressed(p, masks=masks, frame_indices=gt["frame_indices"])
    c = {**cfg, "mask_sequence_b": p}
    rep, _ = _render(tmp_path_factory, c, "seq_out", ["short_dissolve"])
    assert any("disagree with tracking" in w for w in rep["warnings"])
    assert rep["masks"]["temporal_qa_b"]["min_area_px"] > 0


def test_opaque_rgba_full_frame_mask_is_rejected(tmp_path_factory, disc_pair):
    cfg, _, _ = disc_pair
    d = tmp_path_factory.mktemp("rgba")
    full = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
    cv2.imwrite(str(d / "m.png"), full)
    rep, _ = _render(tmp_path_factory, {**cfg, "mask_b": str(d / "m.png")}, "rgba_out", ["short_dissolve"])
    assert rep["pair_fallback"] == "hard_cut"
    assert any("not a subject mask" in r for r in rep["fallback_reasons"])
