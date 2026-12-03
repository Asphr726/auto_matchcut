"""Robustness features added for real footage: source-frame anchors across frame rates,
burned-in overlays (subtitles), fold repair, face-pair selection, mask fragments."""
import numpy as np
import pytest

from matchcut_morph import media
from matchcut_morph import face as FR
from matchcut_morph import masks as MK
from matchcut_morph import overlay as OV
from matchcut_morph import tracking as TR
from matchcut_morph.mesh import Mesh, bad_triangles, build_fixed_mesh


def _numbered_video(path, n, fps, size=(64, 48)):
    W, H = size
    with media.VideoWriter(str(path), (W, H), fps, crf=0) as w:
        for i in range(n):
            f = np.zeros((H, W, 3), np.uint8)
            f[:, : (i % W) + 1] = 255            # frame number encoded as a bar width
            f[:, :, 1] = (i * 37) % 256
            w.write(f)


def test_anchor_frame_maps_to_identical_work_frame(tmp_path):
    from matchcut_morph.renderer import _work_index_of_source_frame

    p = tmp_path / "v24.mp4"
    _numbered_video(p, 60, 24)
    info = media.probe(str(p))
    src = {i: f for i, f in media.iter_frames(str(p), 24.0)}
    for j in (10, 37, 45):
        k, d = _work_index_of_source_frame(str(p), info, 30.0, j)
        work = {i: f for i, f in media.iter_frames(str(p), 30.0, start_frame=k, end_frame=k + 1)}
        assert d < 1.0
        assert np.abs(work[k].astype(int) - src[j]).mean() < 1.0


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
    assert MK.main_component(out)[1]["n_components"] == 1
    assert out[:88].sum() == m[:88].sum()        # nothing added outside the band
    one = np.zeros_like(m)
    one[20:100, 80:120] = 1                       # not split -> untouched
    assert OV.bridge_mask(one, O)[1] == 0


def test_unflip_repair_moves_little():
    g = np.stack(np.meshgrid(np.arange(5) * 20.0, np.arange(5) * 20.0), -1).reshape(-1, 2)
    m = build_fixed_mesh(g, g)
    P = g.copy()
    P[12] += [0, 23]                              # centre vertex pushed through its lower neighbours
    assert bad_triangles(m, P).any()
    rep, fixed = TR.repair_folds(P[None].repeat(2, 0), g, m.tris, anchor_pos=0)
    assert not bad_triangles(m, rep[1]).any()
    assert fixed[1] < 10.0


def test_face_pairs_reject_near_collinear():
    pa = np.array([[10, 10], [50, 10], [30, 10.5], [30, 40]], float)    # 3rd lies on segment 0-1
    mask = np.ones((60, 60), np.float32)
    keep = FR.select_pairs(pa, pa.copy(), mask, mask)
    assert 2 not in keep and {0, 1, 3} <= set(keep.tolist())


def test_drop_fragments_keeps_large_parts():
    m = np.zeros((100, 100), np.float32)
    m[10:60, 10:60] = 1
    m[80:83, 80:83] = 1                           # speck
    m[70:95, 10:40] = 1                           # a real second part (30 % of main)
    out, n, frac = MK.drop_fragments(m, 0.05)
    assert n == 1 and out[81, 81] == 0 and out[80, 20] == 1


@pytest.mark.parametrize("bad", [{"face_landmarks": "yes"}, {"detect_overlays": 1}])
def test_new_edit_fields_validated(bad):
    from matchcut_morph.config import ConfigError, from_dict

    with pytest.raises(ConfigError):
        from_dict({"video_a": "a.mp4", "video_b": "b.mp4", "anchor_frame_b": 3, "edit": bad}, check_files=False)


def test_anchor_frame_or_time_required():
    from matchcut_morph.config import ConfigError, from_dict

    with pytest.raises(ConfigError):
        from_dict({"video_a": "a.mp4", "video_b": "b.mp4"}, check_files=False)
    with pytest.raises(ConfigError):
        from_dict({"video_a": "a.mp4", "video_b": "b.mp4", "anchor_frame_b": 3, "anchor_time_b_s": 1.0},
                  check_files=False)
    cfg = from_dict({"video_a": "a.mp4", "video_b": "b.mp4", "anchor_frame_b": 3.0}, check_files=False)
    assert cfg.anchor_frame_b == 3 and isinstance(cfg.anchor_frame_b, int)


# ---------------------------------------------------------------- whole clips + sound
def test_default_timeline_keeps_both_whole_clips():
    from matchcut_morph.config import from_dict
    from matchcut_morph.timing import build_overlap_timeline

    e = from_dict({"video_a": "a", "video_b": "b", "anchor_frame_b": 3}, check_files=False).edit
    assert e.pre_a_s is None and e.post_b_s is None
    tl = build_overlap_timeline(24, 100, 400, 99, 80, e, shot_a=(60, 100), shot_b=(70, 150))
    assert tl.pure_a[0] == 0 and tl.pure_b[-1] == 399            # across shot boundaries, to both ends
    assert tl.total_frames == 100 + (400 - 81)                   # every A frame, then B from the overlap on


def _tone_video(path, n, fps, freq):
    import subprocess

    subprocess.run([media.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate={fps}",
                    "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000", "-frames:v", str(n),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)


def test_full_length_render_streams_frames_and_crossfades_sound(tmp_path):
    from . import synthetic as S
    from matchcut_morph.config import from_dict
    from matchcut_morph.renderer import render_morph_pair

    cfg = S.write_pair(str(tmp_path / "in"), "cup", "moon", n_a=40, n_b=70, anchor_b=30, size=(320, 180),
                       edit={"plate_window_s": 0.5}, pair_id="full")
    rep = render_morph_pair(from_dict(cfg), str(tmp_path / "out"), variants=["short_dissolve", "aligned_hard_cut"])
    tl = rep["timeline"]
    assert tl["pure_a"][0] == 0 and tl["pure_b"][-1] == 69 and tl["total_frames"] == 40 + 70 - 31
    for p in ("morph.mp4", "aligned_hard_cut.mp4"):
        assert rep["outputs"][p]["n_frames"] == tl["total_frames"]
    a = {i: f for i, f in media.iter_frames(cfg["video_a"], 24)}
    out = {i: f for i, f in media.iter_frames(str(tmp_path / "out" / "morph.mp4"), 24)}
    assert np.abs(out[0].astype(int) - a[0]).mean() < 3.0      # starts on A's first frame

    va, vb = tmp_path / "ta.mp4", tmp_path / "tb.mp4"
    _tone_video(va, 48, 24, 440)
    _tone_video(vb, 96, 24, 880)
    silent = tmp_path / "silent.mp4"
    with media.VideoWriter(str(silent), (64, 48), 24) as w:
        for _ in range(100):
            w.write(np.zeros((48, 64, 3), np.uint8))
    media.mux_crossfade_audio(str(silent), (str(va), True, 0.5, 1.5), (str(vb), True, 1.0, 3.0), 0.5)
    info = media.probe(str(silent))
    assert info.has_audio and abs(info.duration - 100 / 24) < 0.1
