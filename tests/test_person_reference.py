"""A1: fixture-driven comparisons with the two local reference renders."""
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchcut_morph.person.config import PersonEdit
from matchcut_morph.person.keyframes import load_fixtures
from matchcut_morph.person.render import render_transition


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=["global", "front"])
def rendered(request):
    mode = request.param
    golden = ROOT / "reference" / "work" / f"trans_{mode}"
    a, b = ROOT / "video/video.mp4", ROOT / "video/movie.MOV"
    if not a.is_file() or not b.is_file() or not golden.is_dir():
        pytest.skip(f"local clips or {golden.name} reference unavailable")
    fixtures = ROOT / "reference/fixtures"
    analysis = load_fixtures(fixtures / "analysis/align_pts.json", fixtures / "seg")
    # The goldens were rendered with the original two-second transition.
    edit = PersonEdit() if mode == "global" else replace(PersonEdit.front(), duration=2.0)
    scores = []

    def compare(frame):
        path = golden / f"{len(scores):04d}.png"
        expected = cv2.imread(str(path))
        assert expected is not None, path
        assert frame.dtype == np.uint8 and frame.shape == (1080, 1920, 3)
        mse = cv2.norm(frame, expected, cv2.NORM_L2SQR) / frame.size
        scores.append(float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse))

    meta = render_transition(a, b, analysis, edit, on_frame=compare)
    return mode, meta, json.loads((golden / "meta.json").read_text()), scores


def test_reference_frames(rendered):
    mode, _, _, scores = rendered
    assert len(scores) == 60
    print(f"{mode}: min/median PSNR {min(scores):.3f}/{np.median(scores):.3f} dB, "
          f"{np.isinf(scores).sum()} exact frames")
    assert min(scores) >= 40, f"{mode} frame {np.argmin(scores)}: {min(scores)} dB"
    assert np.median(scores) >= 48


def test_reference_meta(rendered):
    _, meta, golden, _ = rendered
    for key, value in {"user_last": 225, "user_first_in_transition": 226, "film_next": 27,
                       "n": 60, "res": [1920, 1080]}.items():
        assert meta[key] == golden[key] == value
    assert abs(meta["Tf"][-1] * 24 - 10.22) < 0.01
    for key in ("tau", "Tf"):
        np.testing.assert_allclose(meta[key], golden[key], atol=1e-12, rtol=0)
    assert meta["Rint"] == 9
    assert meta["s"] == pytest.approx(1.78445, abs=1e-5)
    assert [item["j"] for item in meta["camera_track"]] == list(range(1, 13))
    assert all(0 < item["inliers"] <= item["matches"] for item in meta["camera_track"])
    for side in ("u", "m"):
        assert len(meta["lab"][side]["mean"]) == len(meta["lab"][side]["std"]) == 3
