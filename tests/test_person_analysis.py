"""Automatic analysis against the reference, with offline unit coverage."""
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from matchcut_morph.person import analysis
from matchcut_morph.person.keyframes import SourceGeometry, load_fixtures, save_fixtures

ROOT = Path(__file__).resolve().parents[1]


def test_import_does_not_load_model_libraries():
    code = ("import sys; import matchcut_morph.person.analysis; "
            "assert not {'mediapipe', 'insightface', 'onnxruntime'} & sys.modules.keys()")
    subprocess.run([sys.executable, '-c', code], check=True, env=os.environ.copy())


def _face(box):
    return SimpleNamespace(bbox=np.array(box, dtype=float), kps=np.zeros((5, 2)),
                           landmark_2d_106=np.zeros((106, 2)),
                           landmark_3d_68=np.zeros((68, 3)), pose=np.zeros(3))


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    geom = SourceGeometry(design_w=8, design_h=4, film_rows=(1, 3), film_cols_169=(2, 6))
    a = np.zeros((4, 8, 3), np.uint8)
    b = np.zeros((6, 12, 3), np.uint8)
    monkeypatch.setattr(analysis, '_mp_image', lambda x: x)
    points = [SimpleNamespace(x=.5, y=.25, visibility=.9) for _ in range(33)]
    monkeypatch.setattr(analysis, '_pose_model', lambda _: SimpleNamespace(
        detect=lambda image: SimpleNamespace(pose_landmarks=[points])))
    monkeypatch.setattr(analysis, '_segmenter_model', lambda _: None)
    monkeypatch.setattr(analysis, '_masks', lambda seg, img, box: {
        name: np.zeros(img.shape[:2], np.float32) for name in ('head', 'headneck', 'person')})
    return geom, a, b, tmp_path


@pytest.mark.parametrize('side', ['A', 'B'])
def test_no_face_reports_side_and_frame(monkeypatch, stubbed, side):
    geom, a, b, root = stubbed
    calls = iter([[]] if side == 'A' else [[_face([0, 0, 1, 1])], []])
    monkeypatch.setattr(analysis, '_face_model', lambda _: SimpleNamespace(get=lambda image: next(calls)))
    with pytest.raises(analysis.AnalysisError, match=rf'Side {side}, frame {37 if side == "A" else 42}.*no face'):
        analysis.analyze_keyframes(a, b, geom, root, user_frame=37, film_frame=42)


@pytest.mark.parametrize('points', [[], [SimpleNamespace(x=.2, y=.3, visibility=1)] * 12,
                                    [SimpleNamespace(x=float('nan'), y=.3, visibility=1)] * 33])
def test_missing_or_invalid_pose(monkeypatch, points):
    monkeypatch.setattr(analysis, '_mp_image', lambda x: x)
    pose = SimpleNamespace(detect=lambda image: SimpleNamespace(pose_landmarks=[points] if points else []))
    with pytest.raises(analysis.AnalysisError, match=r'Side B, frame 71:.*(pose|shoulder)'):
        analysis._pose_points(pose, np.zeros((4, 8, 3), np.uint8), 'B', 71)


def test_largest_face_pose_mapping_and_fixture_roundtrip(monkeypatch, stubbed, tmp_path):
    geom, a, b, root = stubbed
    small, large = _face([0, 0, 1, 1]), _face([0, 0, 4, 3])
    monkeypatch.setattr(analysis, '_face_model', lambda _: SimpleNamespace(get=lambda image: [small, large]))
    seen = []
    points = [SimpleNamespace(x=.5, y=.25, visibility=.9) for _ in range(33)]
    monkeypatch.setattr(analysis, '_pose_model', lambda _: SimpleNamespace(
        detect=lambda image: (seen.append(image.shape) or SimpleNamespace(pose_landmarks=[points]))))
    result = analysis.analyze_keyframes(a, b, geom, root)
    assert seen == [(4, 8, 3), (2, 12, 3)]
    for side in (result.u, result.m):
        np.testing.assert_array_equal(side.bbox, large.bbox)
        assert side.extra['face_count'] == 2
        assert side.extra['face_selection'] == 'largest_bbox'
        assert len(side.extra['pose_kp']) == 33
    np.testing.assert_allclose(result.m.shoulders, [[8, 1], [8, 1]])
    save_fixtures(result, tmp_path / 'points.json', tmp_path / 'seg')
    loaded = load_fixtures(tmp_path / 'points.json', tmp_path / 'seg')
    np.testing.assert_allclose(loaded.m.shoulders, result.m.shoulders)
    np.testing.assert_array_equal(loaded.u.head, result.u.head)


def test_model_directory_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv('MATCHCUT_MODEL_DIR', str(tmp_path / 'env'))
    assert analysis._resolve_model_dir() == tmp_path / 'env'
    assert analysis._resolve_model_dir(tmp_path / 'explicit') == tmp_path / 'explicit'
    monkeypatch.delenv('MATCHCUT_MODEL_DIR')
    assert analysis._resolve_model_dir() == Path('~/.cache/matchcut_morph').expanduser().resolve()


def test_failed_model_download_leaves_no_partial_file(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise OSError('offline')
    monkeypatch.setattr(analysis.urllib.request, 'urlopen', fail)
    name = 'pose_landmarker_heavy.task'
    for _ in range(2):
        with pytest.raises(RuntimeError, match='Cannot download model.*offline'):
            analysis._ensure_task_model(tmp_path, name)
        assert not list(tmp_path.iterdir())


def test_two_pass_masks(monkeypatch):
    calls = []
    def confidence(segmenter, image):
        calls.append(image.copy())
        out = np.zeros((6, *image.shape[:2]), np.float32)
        out[1] = .1 if len(calls) == 1 else .4
        out[2] = .2
        out[3] = .1
        out[0] = .3
        return out
    monkeypatch.setattr(analysis, '_confidences', confidence)
    image = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
    masks = analysis._masks(None, image, np.array([4, 0, 6, 3]))
    assert [x.shape for x in calls] == [(8, 8, 3), (4, 4, 3)]
    np.testing.assert_array_equal(calls[1], image[:, 3:7])
    assert masks['head'][0, 0] == pytest.approx(51 / 255)
    assert masks['head'][0, 3] == pytest.approx(127 / 255)
    assert masks['headneck'][0, 3] == pytest.approx(178 / 255)
    assert masks['person'][0, 0] == pytest.approx(178 / 255)


@pytest.fixture(scope='module')
def measured():
    root = analysis._resolve_model_dir()
    files = [ROOT / 'reference/work/frames/v/0235.png', ROOT / 'reference/work/frames/m/0001.png',
             ROOT / 'reference/fixtures/analysis/align_pts.json',
             *[ROOT / f'reference/fixtures/seg/{side}_{name}.png' for side in ('u', 'm')
               for name in ('head', 'headneck', 'person')],
             *[root / name for name in analysis._MODEL_URLS],
             *[root / 'insightface/models/buffalo_l' / name for name in analysis._FACE_FILES]]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        pytest.skip('reference inputs or local models missing: ' + ', '.join(missing))
    a, b = (cv2.imread(str(p)) for p in files[:2])
    assert a is not None and b is not None
    # Make accidental network use fail even if a model disappears after the check.
    def offline_face_download(sub_dir, name, root, **kwargs):
        package = Path(root) / sub_dir / name
        if not all((package / name).is_file() for name in analysis._FACE_FILES):
            raise AssertionError('network forbidden')
        return str(package)

    with patch('urllib.request.urlopen', side_effect=AssertionError('network forbidden')), \
         patch('insightface.utils.storage.download', side_effect=offline_face_download):
        actual = analysis.analyze_keyframes(a, b, model_dir=root)
    expected = load_fixtures(ROOT / 'reference/fixtures/analysis/align_pts.json', ROOT / 'reference/fixtures/seg')
    return actual, expected


@pytest.mark.parametrize('side', ['u', 'm'])
def test_reference_accuracy(measured, side):
    actual, expected = (obj.side(side) for obj in measured)
    landmark_errors = np.linalg.norm(actual.lmk106 - expected.lmk106, axis=1)
    bbox_errors = np.abs(actual.bbox - expected.bbox)
    shoulder_errors = np.linalg.norm(actual.shoulders - expected.shoulders, axis=1)
    ious = {}
    for name in ('head', 'headneck', 'person'):
        a, b = getattr(actual, name) > .5, getattr(expected, name) > .5
        ious[name] = np.count_nonzero(a & b) / np.count_nonzero(a | b)
    print(f'{side}: lmk mean={landmark_errors.mean():.4f} max={landmark_errors.max():.4f}; '
          f'bbox={bbox_errors.tolist()}; shoulders={shoulder_errors.tolist()}; IoU={ious}')
    assert landmark_errors.mean() <= 2
    assert landmark_errors.max() <= 6
    assert np.all(bbox_errors <= 3)
    assert np.all(shoulder_errors <= 5)
    assert all(value >= .93 for value in ious.values())
