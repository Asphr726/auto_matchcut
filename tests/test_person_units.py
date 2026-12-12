"""Person pipeline checks that do not require rendering a full transition."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchcut_morph.person import sources
from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.flowinterp import ramp, timeline
from matchcut_morph.person.geometry import Geometry, apply, ray_pts
from matchcut_morph.person.keyframes import SourceGeometry, load_fixtures
from matchcut_morph.person.render import render_transition
from matchcut_morph.person.weights import validity


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def analysis():
    fixtures = ROOT / "reference/fixtures"
    return load_fixtures(fixtures / "analysis/align_pts.json", fixtures / "seg")


def test_edit_json_round_trip():
    for edit in (PersonEdit(), PersonEdit.front()):
        assert PersonEdit.from_dict(json.loads(json.dumps(edit.to_dict()))) == edit
    with pytest.raises(ValueError, match="head_growth"):
        PersonEdit.from_dict({"head_growth": 0.01})
    with pytest.raises(ValueError, match="bg_mode"):
        PersonEdit.from_dict({"bg_mode": "unknown"})


def test_speed_ramps():
    assert [ramp(t, (0.25, 0.75)) for t in (0, 0.5, 1)] == [0, 0.5, 1]
    timing = timeline(PersonEdit(), SourceGeometry())
    assert timing.Rint == 9 and timing.user_last == 225
    assert timing.tau[0] * 30 + 1 == pytest.approx(226)
    assert timing.tau[-1] == 234 / 30
    assert timing.Tf[0] == 0
    assert timing.Tf[-1] * 24 == pytest.approx(10.22, abs=0.01)
    assert timing.need_j == 12
    assert timing.film_next({25: 10, 26: 10, 27: 11, 28: 11}) == 27


def test_ray_tolerates_25_missing_pixels_but_not_26():
    mask = np.zeros((10, 90), np.float32)
    mask[5, [4, 30, 57]] = 1
    assert ray_pts(mask, np.array([1, 5]), [0, 90]) == [(30, 5), None]


def test_geometry_endpoints(analysis):
    geometry = Geometry(analysis, PersonEdit(), SourceGeometry())
    assert geometry.CU.shape == geometry.CM.shape == (113, 2)
    assert geometry.ring.shape == (48, 2)
    assert geometry.grid_shape == (90, 160)
    np.testing.assert_allclose(apply(geometry.S1, geometry.CM[:106]), analysis.m.lmk106)
    start = geometry.warp(np.eye(2, 3), 0, 0)
    np.testing.assert_array_equal(start.du, 0)
    maps = start.maps(*geometry.quarter)
    assert all(m.dtype == np.float32 for m in maps)
    np.testing.assert_array_equal(maps.ux, geometry.quarter[0])
    np.testing.assert_array_equal(maps.uy, geometry.quarter[1])


def test_feather_only_outside_picture():
    x = np.array([-150, -135, -120, 100, 1400, 1415, 1430], np.float32)
    result = validity(x, 0, 1280, 720, 120, 30)
    np.testing.assert_array_equal(result, [0, 0.5, 1, 1, 1, 0.5, 0])


@pytest.mark.parametrize("clip,folder,indices", [
    ("video.mp4", "v", (1, 2, 235)),
    ("movie.MOV", "m", (1, 2, 79)),
])
def test_native_pipe_matches_pngs(clip, folder, indices):
    video = ROOT / "video" / clip
    pngs = ROOT / "reference/work/frames" / folder
    if not video.is_file() or not pngs.is_dir():
        pytest.skip("native clip or extracted reference frames unavailable")
    checked = []
    for i, frame in enumerate(sources.native_frames(video, 1, max(indices)), 1):
        if i in indices:
            expected = cv2.imread(str(pngs / f"{i:04d}.png"))
            assert np.array_equal(frame, expected), f"{clip} native frame {i}"
            checked.append(i)
    assert tuple(checked) == indices


def test_debug_export_and_callback(tmp_path, monkeypatch, analysis):
    # A two-frame transition with a repeated first film frame, then a pan.
    geom = SourceGeometry(user_key_frame=3, film_key_frame=4, pulldown_scan=3, film_rows=(0, 180),
                          film_cols_169=(30, 350), film_cols_src=(0, 380))
    edit = PersonEdit(n=2, res=(320, 180))
    rng = np.random.default_rng(4)
    user = rng.integers(256, size=(720, 1280, 3), dtype=np.uint8)
    film = rng.integers(256, size=(180, 380, 3), dtype=np.uint8)

    def native_frames(path, first, last):
        if path == "a":
            assert (first, last) == (2, 3)
            yield from (user, user)
        else:
            assert (first, last) == (4, 6)
            yield from (film, film, np.roll(film, 2, axis=1))

    monkeypatch.setattr(sources, "native_frames", native_frames)
    frames = []
    meta = render_transition("a", "b", analysis, edit, tmp_path, geom, debug=2, on_frame=frames.append)
    assert meta == json.loads((tmp_path / "meta.json").read_text())
    assert meta["film_next"] == 6
    assert len(frames) == 2
    for i, frame in enumerate(frames):
        assert np.array_equal(frame, cv2.imread(str(tmp_path / f"{i:04d}.png")))
        weights = cv2.imread(str(tmp_path / f"w{i:04d}.png"), cv2.IMREAD_GRAYSCALE)
        assert weights.shape == (45, 80)
        for side in ("u", "m"):
            assert cv2.imread(str(tmp_path / f"{side}{i:04d}.png")).shape == (180, 320, 3)
