"""CPU key-frame analysis, following reference/scripts/{align_pts,landmarks,seg}.py.

Model libraries and model files are loaded only on first analysis, and cached per
resolved model directory for the process lifetime. Results use design coordinates
and PNG mask precision, so they can be written with ``keyframes.save_fixtures``.
"""
from __future__ import annotations

import atexit
from functools import lru_cache
import os
from pathlib import Path
import tempfile
from threading import RLock
import urllib.request

import cv2
import numpy as np

from .keyframes import KeyAnalysis, SideAnalysis, SourceGeometry, quantize_mask


class AnalysisError(ValueError):
    """A key frame lacks the features required for alignment."""


class NoFaceError(AnalysisError):
    """The automatic pipeline can still align these clips by segmentation."""


_MODEL_URLS = {
    "pose_landmarker_heavy.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
    ),
}
_FACE_FILES = ("det_10g.onnx", "2d106det.onnx", "1k3d68.onnx")
# The Tasks instances are stateful. Also serialize cache misses so concurrent
# callers cannot initialize duplicate models in the same process.
_MODEL_LOCK = RLock()


def _resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    return Path(
        model_dir if model_dir is not None
        else os.environ.get("MATCHCUT_MODEL_DIR", "~/.cache/matchcut_morph")
    ).expanduser().resolve()


def _ensure_task_model(root: Path, filename: str) -> Path:
    path = root / filename
    if path.is_file():
        return path
    url = _MODEL_URLS[filename]
    temporary = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        # Publish only complete downloads; a failed request cannot poison the
        # next run with a partially written model.
        with tempfile.NamedTemporaryFile(dir=root, suffix=".part", delete=False) as out:
            temporary = Path(out.name)
            with urllib.request.urlopen(url, timeout=60) as response:
                import shutil

                shutil.copyfileobj(response, out)
        temporary.replace(path)
    except Exception as exc:
        raise RuntimeError(f"Cannot download model {filename} from {url} to {path}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=None)
def _face_model(root: Path):
    from insightface.app import FaceAnalysis

    face_root = root / "insightface"
    package = face_root / "models" / "buffalo_l"
    try:
        if not all((package / name).is_file() for name in _FACE_FILES):
            # InsightFace's downloader uses its official model-zoo release.
            # force=True also repairs an existing but incomplete directory.
            from insightface.utils.storage import download

            download("models", "buffalo_l", root=str(face_root), force=True)
        if not all((package / name).is_file() for name in _FACE_FILES):
            raise FileNotFoundError(f"buffalo_l is incomplete in {package}")
        app = FaceAnalysis(
            name="buffalo_l", root=str(face_root), providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68"],
        )
        app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.3)
        return app
    except Exception as exc:
        raise RuntimeError(f"Cannot download or load InsightFace buffalo_l in {package}: {exc}") from exc


@lru_cache(maxsize=None)
def _pose_model(root: Path):
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    path = _ensure_task_model(root, "pose_landmarker_heavy.task")
    model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(path), delegate=mpt.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.2,
    ))
    # Close cached Tasks before Python tears down their dispatcher modules.
    atexit.register(model.close)
    return model


@lru_cache(maxsize=None)
def _segmenter_model(root: Path, *, categories=False):
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    path = _ensure_task_model(root, "selfie_multiclass_256x256.tflite")
    model = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(path), delegate=mpt.BaseOptions.Delegate.CPU),
        output_confidence_masks=not categories, output_category_mask=categories,
    ))
    atexit.register(model.close)
    return model


def _mp_image(image_bgr: np.ndarray):
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _select_face(detector, image: np.ndarray, side: str, frame: int):
    faces = detector.get(image)
    if not faces:
        raise NoFaceError(f"Side {side}, frame {frame}: no face detected")
    face = max(faces, key=lambda f: float(
        (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    ))
    return face, len(faces)


def candidate_face(image: np.ndarray, side: str, frame: int):
    """Use only the cached CPU face model during the key-frame search."""
    with _MODEL_LOCK:
        face, _ = _select_face(_face_model(_resolve_model_dir()), image, side, frame)
    return face


def film_design_frame(native, geom, flip_b):
    """Mirror about the centre of the selected crop, which can be off-centre in B."""
    image = geom.film_key_design(native)
    return cv2.flip(image, 1) if flip_b else image


def _pose_points(pose, image: np.ndarray, side: str, frame: int,
                 x_offset: float = 0, scale: float = 1) -> np.ndarray:
    result = pose.detect(_mp_image(image))
    if not result.pose_landmarks or len(result.pose_landmarks[0]) <= 12:
        raise AnalysisError(f"Side {side}, frame {frame}: no pose / shoulder landmarks detected")
    height, width = image.shape[:2]
    try:
        points = np.asarray([
            [(p.x * width - x_offset) * scale, p.y * height * scale, p.visibility]
            for p in result.pose_landmarks[0]
        ], np.float64)
    except (AttributeError, TypeError, ValueError) as exc:
        raise AnalysisError(f"Side {side}, frame {frame}: missing pose / shoulder landmarks") from exc
    if not np.isfinite(points[[11, 12], :2]).all():
        raise AnalysisError(f"Side {side}, frame {frame}: invalid shoulder landmarks")
    return points


def subject_masks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest hair and person components as binary masks."""
    with _MODEL_LOCK:
        model = _segmenter_model(_resolve_model_dir(), categories=True)
        result = model.segment(_mp_image(image))
        labels = result.category_mask.numpy_view().reshape(image.shape[:2])

    def largest(binary):
        mask = binary.astype(np.uint8)
        n, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            return mask
        return (components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)

    return largest(labels == 1), largest(labels > 0)


def _confidences(segmenter, image: np.ndarray) -> np.ndarray:
    result = segmenter.segment(_mp_image(image))
    return np.stack([
        mask.numpy_view().astype(np.float32).reshape(image.shape[:2])
        for mask in result.confidence_masks
    ])


def _masks(segmenter, image: np.ndarray, bbox: np.ndarray) -> dict[str, np.ndarray]:
    height, width = image.shape[:2]
    pad = (width - height) // 2
    square = cv2.copyMakeBorder(image, pad, pad, 0, 0, cv2.BORDER_REFLECT_101)
    full = _confidences(segmenter, square)[:, pad:pad + height]
    cx = (bbox[0] + bbox[2]) / 2
    x0 = int(np.clip(cx - height / 2, 0, width - height))
    crop = _confidences(segmenter, np.ascontiguousarray(image[:, x0:x0 + height]))
    conf = full.copy()
    conf[:, :, x0:x0 + height] = crop
    # seg.py replaces these columns directly (despite its seam-feather comment).
    head = conf[1] + conf[3]
    return {
        "head": quantize_mask(head),
        "headneck": quantize_mask(head + conf[2]),
        "person": quantize_mask(1 - conf[0]),
    }


def analyze_keyframes(
    user_key_bgr: np.ndarray,
    film_native_bgr: np.ndarray,
    geom: SourceGeometry = SourceGeometry(),
    model_dir: str | Path | None = None,
    *,
    user_frame: int | None = None,
    film_frame: int | None = None,
    flip_b: bool = False,
) -> KeyAnalysis:
    """Analyze A's design frame and B's rotated, full native frame on CPU.

    Frame numbers are 1-based and default to ``geom``'s key-frame numbers.
    Missing faces or shoulders raise :class:`AnalysisError`, never a fallback.
    Models come from ``model_dir``, then ``MATCHCUT_MODEL_DIR``, then
    ``~/.cache/matchcut_morph``; missing files download on first use.
    """
    user_frame = geom.user_key_frame if user_frame is None else user_frame
    film_frame = geom.film_key_frame if film_frame is None else film_frame
    for image, side, frame in ((user_key_bgr, "A", user_frame), (film_native_bgr, "B", film_frame)):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or not image.size):
            raise AnalysisError(f"Side {side}, frame {frame}: expected a nonempty uint8 BGR frame")
    if user_key_bgr.shape[:2] != (geom.design_h, geom.design_w):
        raise AnalysisError(f"Side A, frame {user_frame}: expected design-size key frame")
    if (film_native_bgr.shape[0] < geom.film_rows[1]
            or film_native_bgr.shape[1] < geom.film_cols_169[1]):
        raise AnalysisError(f"Side B, frame {film_frame}: native frame is smaller than geometry crops")

    root = _resolve_model_dir(model_dir)
    film_design = film_design_frame(film_native_bgr, geom, flip_b)
    with _MODEL_LOCK:
        detector = _face_model(root)
        # Detect both faces before loading the other models: blank input fails
        # clearly without requiring an unrelated pose or segmentation download.
        faces = [
            _select_face(detector, user_key_bgr, "A", user_frame),
            _select_face(detector, film_design, "B", film_frame),
        ]
        pose = _pose_model(root)
        r0, r1 = geom.film_rows
        c0, c1 = geom.film_cols_169
        pose_image = film_native_bgr[r0:r1]
        pose_left = c0
        if flip_b:
            pose_image = cv2.flip(pose_image, 1)
            pose_left = pose_image.shape[1] - c1
        points = [
            _pose_points(pose, user_key_bgr, "A", user_frame),
            _pose_points(pose, pose_image, "B", film_frame,
                         x_offset=pose_left, scale=geom.design_w / (c1 - c0)),
        ]
        segmenter = _segmenter_model(root)
        sides = []
        for image, (face, count), kp in zip((user_key_bgr, film_design), faces, points):
            extra = {
                "kps": np.asarray(face.kps).tolist(),
                "lmk68": np.asarray(face.landmark_3d_68)[:, :2].tolist(),
                "pose": np.asarray(face.pose).tolist(),
                "pose_kp": kp.tolist(),
                "face_count": count,
            }
            if count > 1:
                extra["face_selection"] = "largest_bbox"
            bbox = np.asarray(face.bbox, np.float64).copy()
            sides.append(SideAnalysis(
                bbox=bbox, lmk106=np.asarray(face.landmark_2d_106, np.float64).copy(),
                shoulders=kp[[11, 12], :2].copy(), extra=extra,
                **_masks(segmenter, image, bbox),
            ))
    return KeyAnalysis(u=sides[0], m=sides[1])
