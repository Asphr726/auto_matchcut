"""Cut search, frame-boundary, fallback and CLI integration tests on synthetic clips."""
import json
import os
import math

import numpy as np
import pytest

from matchcut_edit import cli, geometry as G, media, schema
from matchcut_edit.cut_search import PairAnalysis
from matchcut_edit.pipeline import run

from .conftest import A_DISC, B_DISC

SMALL = {"output_width": 320, "output_height": 180, "pre_a_s": 0.75, "post_b_s": 1.0, "min_pre_a_s": 0.5,
         "min_post_b_s": 0.5, "hold_s": 0.1, "release_duration_s": 0.4, "min_release_s": 0.3, "search_fps": 6}


def _cfg(a, b, **kw):
    edit = {**SMALL, **kw.pop("edit", {})}
    return schema.from_dict({"video_a": a, "video_b": b, "use_models": False, "edit": edit, **kw})


def _psnr(x, y):
    mse = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def test_matched_frame_ranks_above_distractors(synth):
    cfg = _cfg(synth["a"], synth["b"], anchor_a={"bbox_xyxy_norm": [A_DISC[0] - 0.12, A_DISC[1] - 0.2, A_DISC[0] + 0.12, A_DISC[1] + 0.2]})
    pa = PairAnalysis(cfg, cache_dir=None)
    cut = pa.search()
    assert 20 <= cut.frame_index_b_first <= 40, cut.top_candidates
    # the disc frames should beat every distractor (square) frame in the top list
    top = cut.top_candidates[0]
    assert 20 <= top["frame_b"] <= 40


def test_alignment_moves_b_disc_onto_a_disc(synth):
    # bboxes around the discs (normalised, display frame)
    ar = A_DISC[2] * 180 / 320
    br = B_DISC[2] * 180 / 320
    cfg = _cfg(synth["a"], synth["b"],
               anchor_a={"bbox_xyxy_norm": [A_DISC[0] - ar, A_DISC[1] - A_DISC[2], A_DISC[0] + ar, A_DISC[1] + A_DISC[2]]},
               anchor_b={"bbox_xyxy_norm": [B_DISC[0] - br, B_DISC[1] - B_DISC[2], B_DISC[0] + br, B_DISC[1] + B_DISC[2]]},
               edit={})
    pa = PairAnalysis(cfg, cache_dir=None)
    cut = pa.search()
    R = cut.transform_b_to_a
    W, H = pa.canvas
    cb = np.array([B_DISC[0] * W, B_DISC[1] * H])
    ca = np.array([A_DISC[0] * W, A_DISC[1] * H])
    raw_err = np.linalg.norm(cb - ca)
    err = np.linalg.norm(G.apply(R, [cb])[0] - ca)
    s = math.exp(G.decompose(R)[0])
    assert err < 0.25 * raw_err, (err, raw_err)
    assert abs(s - A_DISC[2] / B_DISC[2]) < 0.06  # ~1.18 expected


def test_frame_boundary_in_encoded_output(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["b"])
    rep = run(cfg, str(tmp_path / "out"), cache_dir=None, variants=["hard_cut", "aligned_hard_cut"], log=lambda *a: None)
    c = rep["cut"]
    meta = rep["outputs"]["hard_cut"]
    out = media.read_frames(meta["path"], 24)
    k = meta["boundary_output_index"]
    a_last = media.read_frames(synth["a"], 24, None, c["frame_index_a_last"], c["frame_index_a_last"] + 1)[0]
    b_first = media.read_frames(synth["b"], 24, None, c["frame_index_b_first"], c["frame_index_b_first"] + 1)[0]
    assert len(out) == meta["n_frames"]
    assert _psnr(out[k - 1], a_last) > 30 and _psnr(out[k], b_first) > 30
    # neighbours are *not* duplicates of the boundary frames from the other clip
    assert _psnr(out[k - 1], b_first) < 25 and _psnr(out[k], a_last) < 25
    # no black separator frames
    assert min(f.mean() for f in out) > 15


def test_output_properties_1280x720(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["b"], edit={"output_width": 1280, "output_height": 720})
    rep = run(cfg, str(tmp_path / "hd"), cache_dir=None, variants=["anchor_release"], log=lambda *a: None)
    p = media.probe_output(rep["outputs"]["anchor_release"]["path"])
    assert (p["width"], p["height"]) == (1280, 720)
    assert abs(p["fps"] - 24) < 0.01 and p["yuv420p"] and p["codec"] == "h264"
    assert p["n_frames"] == rep["outputs"]["anchor_release"]["n_frames"]
    assert abs(p["duration"] - p["n_frames"] / 24) <= 1 / 24 + 1e-6


def test_no_anchor_no_model_fallback_still_renders(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["b_30fps"])  # different fps source, no anchors, no models
    rep = run(cfg, str(tmp_path / "fb"), cache_dir=None, log=lambda *a: None)
    for v in ["raw_concat", "hard_cut", "aligned_hard_cut", "anchor_release", "dissolve", "shape_reveal"]:
        assert media.probe_output(rep["outputs"][v]["path"])["n_frames"] > 10
    js = json.load(open(tmp_path / "fb" / "report.json"))
    assert js["cut"]["confidence_label"] in ("high", "medium", "low")
    for f in ["selected_cut_frames.png", "cut_contact_sheet.png", "transform_timeline.png", "report.md"]:
        assert (tmp_path / "fb" / f).exists()


def test_identity_transform_marks_fallback(synth, tmp_path, monkeypatch):
    from matchcut_edit import cut_search

    cfg = _cfg(synth["a"], synth["b"])
    pa = PairAnalysis(cfg, cache_dir=None)
    best = pa.evaluate_pair(10, 10, res=1.0, refine=False)
    best["method"] = "identity"
    res = pa._result(best, [best], None, [], 0.0, "search")
    assert res.fallback_reason and np.allclose(res.transform_b_to_a, G.identity())


def test_letterbox_and_portrait_inputs(synth, tmp_path):
    cfg = _cfg(synth["a_letterbox"], synth["b_portrait"])
    pa = PairAnalysis(cfg, cache_dir=None)
    assert pa.A.crop[1] > 0.1 and pa.A.crop[3] < 0.9  # bars detected
    W, H = pa.canvas
    assert abs(W / H - (320 / 168)) < 0.05  # canvas follows A's active aspect
    rep = run(cfg, str(tmp_path / "lb"), cache_dir=None, variants=["anchor_release"], log=lambda *a: None)
    out = media.read_frames(rep["outputs"]["anchor_release"]["path"], 24)
    assert out.shape[1:3] == (180, 320)
    # canvas pixels covered (no black holes inside the active picture)
    ox, oy = rep["canvas_offset"]
    cw, ch = rep["canvas"]
    act = out[:, oy + 2:oy + ch - 2, ox + 2:ox + cw - 2]
    assert (act.reshape(len(out), -1, 3).max(-1) > 8).mean() > 0.995


def test_fixed_cut_override(synth):
    cfg = _cfg(synth["a"], synth["b"], fixed_cut_a_s=1.5, fixed_cut_b_s=1.0)
    cut = PairAnalysis(cfg, cache_dir=None).search()
    assert cut.frame_index_a_last == 36 and cut.frame_index_b_first == 24


@pytest.mark.parametrize("bad", [
    {"video_a": "/nope.mp4"},
    {"anchor_a": {"bbox_xyxy_norm": [10, 10, 200, 200]}},
    {"edit": {"release_duration_s": -1}},
    {"edit": {"transition": "wormhole"}},
    {"fixed_cut_a_s": float("nan")},
])
def test_invalid_configs(synth, bad):
    d = {"video_a": synth["a"], "video_b": synth["b"], **bad}
    with pytest.raises(schema.ConfigError):
        schema.from_dict(d)


def test_short_clip_empty_window_falls_back(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["short"], edit={"min_post_b_s": 2.0})
    rep = run(cfg, str(tmp_path / "short"), cache_dir=None, variants=["hard_cut"], log=lambda *a: None)
    assert rep["cut"]["fallback_reason"]
    assert media.probe_output(rep["outputs"]["hard_cut"]["path"])["n_frames"] > 0


def test_cli_inspect_and_render(synth, tmp_path, capsys):
    cfgp = tmp_path / "pair.json"
    cfgp.write_text(json.dumps({"video_a": synth["a"], "video_b": synth["b"], "use_models": False, "edit": SMALL}))
    assert cli.main(["inspect", "--config", str(cfgp)]) == 0
    assert cli.main(["render", "--config", str(cfgp), "--output-dir", str(tmp_path / "cli"), "--variants",
                     "hard_cut,anchor_release", "--cache-dir", str(tmp_path / "cache")]) == 0
    assert (tmp_path / "cli" / "anchor_release.mp4").exists()
    # re-render from saved report without searching again
    assert cli.main(["render", "--config", str(cfgp), "--output-dir", str(tmp_path / "cli"), "--variants",
                     "aligned_hard_cut", "--reuse", "--cache-dir", str(tmp_path / "cache")]) == 0
    assert cli.main(["render", "--config", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path / "x")]) != 0


# ---------------------------------------------------------------- regression tests (review findings)
def test_dissolve_and_reveal_boundaries(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["b"], edit={"dissolve_frames": 4, "reveal_duration_s": 5.0})
    rep = run(cfg, str(tmp_path / "dr"), cache_dir=None, variants=["dissolve", "shape_reveal", "hard_cut"],
              log=lambda *a: None)
    d, hc = rep["outputs"]["dissolve"], rep["outputs"]["hard_cut"]
    assert d["boundary_output_index"] == hc["boundary_output_index"] - 4
    assert d["dissolve_output_range"] == [hc["boundary_output_index"] - 4, hc["boundary_output_index"]]
    # a reveal longer than B's segment is clamped so it always completes (last frame = pure B)
    sr = rep["outputs"]["shape_reveal"]
    assert sr["reveal_frames"] <= sr["n_b"]
    out_sr = media.read_frames(sr["path"], 24)
    out_hc = media.read_frames(hc["path"], 24)
    assert _psnr(out_sr[-1], out_hc[-1]) > 35
    # A frames shown behind the reveal never come from beyond A's shot
    assert sr["a_frames_behind_reveal"][1] <= 48


def test_empty_window_fallback_is_honest(synth, tmp_path):
    cfg = _cfg(synth["a"], synth["short"], edit={"min_post_b_s": 2.0, "max_push_in": 1.3})
    rep = run(cfg, str(tmp_path / "e"), cache_dir=None, variants=["aligned_hard_cut"], log=lambda *a: None)
    assert rep["cut"]["fallback_reason"] and rep["cut"]["confidence_label"] == "low"
    assert rep["transform"]["method"] == "identity" and rep["transform"]["push_in"] == 1.0
    assert rep["transform"]["valid"] is False
    assert rep["outputs"]["aligned_hard_cut"].get("fallback") is True
    assert all(os.path.exists(v) for v in rep["diagnostics"].values())


def test_cli_rejects_bad_set_and_configs(synth, tmp_path):
    base = ["auto", "--a", synth["a"], "--b", synth["b"], "--out", str(tmp_path / "x"), "--no-models"]
    assert cli.main(base + ["--set", "foo=1"]) == 2
    assert cli.main(base + ["--set", "easing=ease_in"]) == 2
    assert cli.main(base + ["--set", "easing"]) == 2
    assert cli.main(base + ["--set", 'output_width="1280"']) == 2
    with pytest.raises(schema.ConfigError):
        schema.from_dict({"video_a": synth["a"], "video_b": synth["b"], "fixed_cut_a_s": 1.0})
    with pytest.raises(schema.ConfigError):
        schema.from_dict({"video_a": synth["a"], "video_b": synth["b"], "fixed_cut_a_s": 99, "fixed_cut_b_s": 0.5})
    # the spec's own example field is accepted (alias of max_anchor_drift_s)
    c = schema.from_dict({"video_a": synth["a"], "video_b": synth["b"], "edit": {"search_window_s": 0.35}})
    assert c.edit.max_anchor_drift_s == 0.35


def test_no_dark_border_after_alignment_and_push(synth, tmp_path):
    ar = A_DISC[2] * 180 / 320
    br = B_DISC[2] * 180 / 320
    cfg = _cfg(synth["a"], synth["b"],
               anchor_a={"bbox_xyxy_norm": [A_DISC[0] - ar, A_DISC[1] - A_DISC[2], A_DISC[0] + ar, A_DISC[1] + A_DISC[2]]},
               anchor_b={"bbox_xyxy_norm": [B_DISC[0] - br, B_DISC[1] - B_DISC[2], B_DISC[0] + br, B_DISC[1] + B_DISC[2]]},
               edit={"max_push_in": 1.3})
    rep = run(cfg, str(tmp_path / "nb"), cache_dir=None, variants=["aligned_hard_cut", "anchor_release"],
              log=lambda *a: None)
    for v in ("aligned_hard_cut", "anchor_release"):
        out = media.read_frames(rep["outputs"][v]["path"], 24).astype(np.float32)
        edges = np.concatenate([out[:, 0].reshape(len(out), -1), out[:, -1].reshape(len(out), -1),
                                out[:, :, 0].reshape(len(out), -1), out[:, :, -1].reshape(len(out), -1)], 1)
        assert edges.mean(1).min() > 20, v  # no black rim on any frame


def test_letterbox_with_subtitle_in_bar_and_dark_content():
    from matchcut_edit.framing import detect_active_area

    f = np.full((10, 120, 160, 3), 90, np.uint8)
    f[:, :16] = 0
    f[:, -16:] = 0
    f[::2, -12:-6, 40:120] = 230  # subtitle text inside the bottom bar on half the frames
    x0, y0, x1, y1 = detect_active_area(f)
    assert abs(y0 - 17 / 120) < 0.02 and abs(y1 - 103 / 120) < 0.02
    g = np.full((10, 120, 160, 3), 90, np.uint8)
    g[:, :30] = 5  # dark sky on one side only -> not a letterbox
    assert detect_active_area(g) == (0.0, 0.0, 1.0, 1.0)


def test_release_hold_frames_exactly_locked():
    from matchcut_edit.camera_path import release_path

    canvas = (320, 180)
    base = G.cover_fit((320, 180), canvas)
    R = G.compose(G.similarity(0, 0, 40, 0), G.similarity_about((159.5, 89.5), math.log(1.25)))
    Rs, log = release_path(R, 30, 6, 12, base, (320, 180), canvas)
    for k in range(6):
        assert np.allclose(Rs[k], R, atol=1e-9)


def test_letterbox_does_not_crop_columns():
    from matchcut_edit.framing import detect_active_area

    f = np.full((6, 120, 160, 3), 90, np.uint8)
    f[:, :40] = 0  # thick letterbox (33% each side) must not make columns look dark
    f[:, -40:] = 0
    assert detect_active_area(f)[0] == 0.0 and detect_active_area(f)[2] == 1.0


def test_circle_anchor_aligns_wheel_hubs(wheels):
    from .conftest import WHEEL_A, WHEEL_B

    cfg = _cfg(wheels["a"], wheels["b"], fixed_cut_a_s=1.0, fixed_cut_b_s=0.5)
    pa = PairAnalysis(cfg, cache_dir=None)
    W, H = pa.canvas
    ca = np.array([WHEEL_A[0] * W, WHEEL_A[1] * H])
    cb = np.array([WHEEL_B[0] * W, WHEEL_B[1] * H])
    fa, fb = pa.feats_a(24), pa.feats_b(12)
    assert fa.circle is not None and fb.circle is not None  # both wheels detected as reliable anchors
    cut = pa.search()
    R = cut.transform_b_to_a
    err = np.linalg.norm(G.apply(R, [cb])[0] - ca)
    assert err < 0.03 * math.hypot(W, H), (err, cut.method)  # hubs concentric
    s = math.exp(G.decompose(R)[0])
    assert abs(s - WHEEL_A[2] / WHEEL_B[2]) < 0.15, s       # rims the same size (1.5x, needs widened bound)
    assert cut.score_terms["align"]["circle"] > 0.8


def test_no_circle_anchor_on_non_circular_scene(synth):
    cfg = _cfg(synth["a_letterbox"], synth["b"])
    pa = PairAnalysis(cfg, cache_dir=None)
    # the square-distractor frames must never yield a circle anchor
    assert all(pa.feats_b(j).circle is None for j in range(0, 20, 4))
