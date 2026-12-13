"""Picture and cadence detection on generated footage and the local reference pair."""
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from matchcut_morph import media
from matchcut_morph.person import detect, sources
from matchcut_morph.media import MediaError
from matchcut_morph.person.detect import (
    _aspect_crop, _cadence, _identity, _inspect, detect_source_geometry, detection_report,
)
from matchcut_morph.person.keyframes import SourceGeometry


ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is required to generate test clips")


def clip(path, source, *, vf=None, frames=90):
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-frames:v", str(frames), "-c:v", "ffv1", "-threads", "1", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("source-detect")
    a = clip(d / "a.mkv", "testsrc2=size=160x90:rate=30", frames=30)
    letter = clip(d / "letter.mkv", "testsrc2=size=160x54:rate=30",
                  vf="pad=160:90:0:18:black")
    pillar = clip(d / "pillar.mkv", "testsrc2=size=128x90:rate=30",
                  vf="pad=160:90:16:0:black")
    # A strip with static text is screen UI, not part of the moving picture.
    text = clip(d / "text.mkv", "testsrc2=size=240x180:rate=30",
                vf="pad=320:180:0:0:black,drawtext=text='MENU 123':"
                   "fontcolor=white:fontsize=14:x=244:y=10")
    text_bottom = clip(d / "text_bottom.mkv", "testsrc2=size=160x90:rate=30",
                       vf="pad=160:120:0:0:black,drawtext=text='MENU 123':"
                          "fontcolor=white:fontsize=14:x=10:y=96")
    text_top = clip(d / "text_top.mkv", "testsrc2=size=320x120:rate=30",
                    vf="pad=320:180:0:30:black,drawtext=text='SETTINGS MENU':"
                       "fontcolor=white:fontsize=22:x=8:y=3")
    text_gray = clip(d / "text_gray.mkv", "testsrc2=size=160x90:rate=30",
                     vf="pad=160:120:0:0:gray,drawtext=text='MENU 123':"
                        "fontcolor=white:fontsize=14:x=10:y=96")
    telecine = clip(d / "telecine.mkv", "testsrc2=size=160x90:rate=24",
                    vf="fps=60", frames=90)
    native = clip(d / "native.mkv", "testsrc2=size=160x90:rate=30")
    still = clip(d / "still.mkv", "color=c=blue:size=160x90:rate=30")
    big = clip(d / "big.mkv", "testsrc2=size=1920x1080:rate=30", frames=3)
    clean = clip(d / "clean.mkv", "testsrc2=size=1280x720:rate=30", frames=3)
    a_bordered = clip(d / "a_bordered.mkv", "testsrc2=size=160x90:rate=25",
                      vf="pad=160:122:0:16:black", frames=12)
    return locals()


def test_letterbox_and_pillarbox(videos):
    letter = detect_source_geometry(videos["a"], videos["letter"])
    assert letter.film_rows == (18, 72)
    assert letter.film_cols_169 == (32, 128)
    assert letter.film_cols_src[0] <= letter.film_cols_169[0]
    assert letter.film_cols_src[1] >= letter.film_cols_169[1]
    assert letter.film_cols_active == (0, 160)

    pillar = detect_source_geometry(videos["a"], videos["pillar"])
    assert pillar.film_cols_src == (16, 144)
    assert pillar.film_cols_active == (16, 144)
    assert pillar.film_cols_169 == (16, 144)
    assert pillar.film_rows == (9, 81)


def test_film_last_frame_uses_decoded_count(videos):
    geom = detect_source_geometry(videos["a"], videos["native"])
    # The generated native clip contains exactly 90 decoded frames.
    decoded_count = sum(1 for _ in sources.native_frames(videos["native"], 1, 90))
    assert geom.film_last_frame == decoded_count == 90


def test_sample_frames_only_transfers_selected_native_pixels(videos, monkeypatch):
    path = videos["native"]
    indices = [90, 1, 44, 44, 79]
    expected = {i: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for i, frame in enumerate(sources.native_frames(path, 1, 90), 1) if i in indices}
    info = media.probe(path)
    transferred = []
    popen = subprocess.Popen

    class CountedPipe:
        def __init__(self, pipe):
            self.pipe = pipe

        def read(self, size):
            data = self.pipe.read(size)
            transferred.append(len(data))
            return data

        def close(self):
            self.pipe.close()

    def counted_popen(*args, **kwargs):
        proc = popen(*args, **kwargs)
        proc.stdout = CountedPipe(proc.stdout)
        return proc

    monkeypatch.setattr(detect.subprocess, "Popen", counted_popen)
    actual = detect._sample_frames(path, indices, info)
    assert list(actual) == sorted(expected)
    for index in expected:
        np.testing.assert_array_equal(actual[index], expected[index])
    assert sum(transferred) == len(expected) * info.width * info.height * 3


def test_detection_error_names_side_b_and_file(videos, tmp_path):
    missing = tmp_path / "missing-b.mp4"
    with pytest.raises(MediaError) as caught:
        detect_source_geometry(videos["a"], missing)
    assert str(caught.value).startswith(f"Side B ({missing}):")


@pytest.mark.parametrize("res", [(640, 480), (1080, 1920), (1920, 1082)])
def test_detection_rejects_unsupported_output_aspects(tmp_path, res):
    # Invalid output must fail before trying to inspect either source.
    a, b = tmp_path / "missing-a.mp4", tmp_path / "missing-b.mp4"
    for detect in (detect_source_geometry, SourceGeometry.detect):
        with pytest.raises(ValueError, match="only 16:9 output resolutions"):
            detect(a, b, res)
    with pytest.raises(ValueError, match="only 16:9 output resolutions"):
        _aspect_crop((0, 90, 0, 160), res)


def test_static_text_strip_is_excluded(videos):
    geom = detect_source_geometry(videos["a"], videos["text"])
    assert geom.film_cols_src[1] <= 240
    assert geom.film_cols_169[1] <= 240
    assert geom.film_cols_src[1] - geom.film_cols_src[0] >= 230
    bottom = detect_source_geometry(videos["a"], videos["text_bottom"])
    assert bottom.film_rows == (0, 90)
    top = detect_source_geometry(videos["a"], videos["text_top"])
    assert top.film_rows == (30, 150)
    gray = detect_source_geometry(videos["a"], videos["text_gray"])
    assert gray.film_rows == (0, 90)


@pytest.mark.parametrize("luminance", [128, 160, 180, 200, 230])
def test_opaque_glyph_over_moving_texture_in_encoded_clip(tmp_path, luminance):
    frames = np.random.default_rng(0).integers(30, 220, (12, 360, 640), dtype=np.uint8)
    for frame in frames:
        cv2.putText(frame, "MENU 123", (3, 140), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, luminance, 1, cv2.LINE_8)
    path = tmp_path / "opaque.mkv"
    subprocess.run([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", "640x360", "-r", "30",
        "-i", "pipe:0", "-c:v", "ffv1", "-threads", "1", str(path),
    ], input=frames.tobytes(), check=True, capture_output=True)

    assert _inspect(*_identity(path))[2] == (0, 360, 86, 640)


@pytest.mark.parametrize("persistent", [False, True])
def test_solid_edge_panel_must_persist_across_shots(tmp_path, persistent):
    # The first 90 frames resemble UI: a uniform left band with sharp lines,
    # beside moving picture. In a film, a later shot replaces that whole band.
    rng = np.random.default_rng(0)
    frames = rng.integers(40, 220, (120, 90, 160, 3), dtype=np.uint8)
    panel_frames = frames if persistent else frames[:90]
    panel_frames[:, :, :24] = 100
    panel_frames[:, 20, 4:20] = 240
    panel_frames[:, 50, 4:20] = 240
    path = tmp_path / "panel.mkv"
    subprocess.run([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "160x90", "-r", "30",
        "-i", "pipe:0", "-c:v", "ffv1", "-threads", "1", str(path),
    ], input=frames.tobytes(), check=True, capture_output=True)

    _, count, bounds = _inspect(*_identity(path))
    assert count == 120
    assert bounds == (0, 90, 24 if persistent else 0, 160)


def test_locked_off_film_picture_is_full_width(videos):
    path = ROOT / "video/legally_blonde.mp4"
    if not path.is_file():
        pytest.skip("local Legally Blonde footage is unavailable")
    assert _inspect(*_identity(path))[2] == (125, 956, 0, 1920)
    as_a = SourceGeometry.detect(path, videos["native"])
    assert as_a.user_rows == (125, 956)
    assert as_a.user_cols_169 == (221, 1698)
    as_b = SourceGeometry.detect(videos["a"], path)
    assert as_b.film_rows == (125, 956)
    assert as_b.film_cols_169 == (221, 1698)


def test_pulldown_and_native_cadence(videos):
    telecine = detect_source_geometry(videos["a"], videos["telecine"])
    assert telecine.pulldown
    assert telecine.film_fps_native == pytest.approx(60, abs=0.1)
    assert telecine.film_fps_unique == pytest.approx(24, abs=0.1)
    film = sources.FilmSource(videos["telecine"], telecine, (1920, 1080), 0)
    assert 0.35 <= len(film.uniq) / telecine.pulldown_scan <= 0.45

    for name in ("native", "still"):
        geom = detect_source_geometry(videos["a"], videos[name])
        assert not geom.pulldown
        assert geom.film_fps_native == pytest.approx(30, abs=0.1)
        assert geom.film_fps_unique == pytest.approx(30, abs=0.1)
        film = sources.FilmSource(videos[name], geom, (1920, 1080), 0)
        assert film.uniq == list(range(1, geom.pulldown_scan + 1))


def test_threshold_adapts_to_repeat_noise():
    clean = _cadence([0.01] * 47 + [1.5] * 31, 60)
    noisy = _cadence([0.4] * 47 + [4.5] * 31, 59.94)
    assert clean[0] and noisy[0]
    assert 0.01 < clean[1] < 1.5
    assert 0.4 < noisy[1] < 4.5
    assert noisy[1] > clean[1]
    assert noisy[2] == pytest.approx(23.976)


def test_user_design_resampling_and_clean_noop(videos):
    for name in ("big", "clean"):
        geom = detect_source_geometry(videos[name], videos["native"])
        raw, = sources.native_frames(videos[name], 1, 1)
        actual = sources.UserSource(videos[name], geom, 1)[1]
        expected = raw if name == "clean" else cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(actual, expected)
        if name == "clean":
            assert np.shares_memory(geom.user_design(raw), raw)

    geom = detect_source_geometry(videos["a_bordered"], videos["native"])
    assert geom.user_fps == pytest.approx(25, abs=0.1)
    raw, = sources.native_frames(videos["a_bordered"], 1, 1)
    actual = sources.UserSource(videos["a_bordered"], geom, 1)[1]
    np.testing.assert_array_equal(actual, cv2.resize(raw[16:106], (1280, 720), interpolation=cv2.INTER_AREA))


def test_reference_detection_and_unique_frames():
    a, b = ROOT / "video/video.mp4", ROOT / "video/movie.MOV"
    if not a.is_file() or not b.is_file():
        pytest.skip("local reference footage is unavailable")
    geom = detect_source_geometry(a, b)
    assert geom.film_rows == (60, 1230)
    assert geom.film_cols_169 == (200, 2280)
    assert geom.film_cols_src == (5, 2475)
    assert geom.user_key_frame == 235
    assert geom.user_fps == 30
    assert geom.film_key_frame == 1
    assert geom.film_last_frame == 341
    assert geom.film_fps_unique == 24
    assert geom.pulldown
    report = json.loads(json.dumps(detection_report(geom)))
    assert report["user_fps_native"] == pytest.approx(29.87)
    assert report["film_fps_native"] == pytest.approx(59.98)
    assert report["film_rows"] == [60, 1230]
    expected = sources.FilmSource(b, SourceGeometry(), (1920, 1080), 0).uniq
    actual = sources.FilmSource(b, geom, (1920, 1080), 0).uniq
    assert actual == expected
