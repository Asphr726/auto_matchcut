# Third-party components

The person transition uses pretrained models for inference:

| Model | Use | Licence information |
| --- | --- | --- |
| [InsightFace buffalo_l](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) | Face detection and landmarks | InsightFace states that its pretrained models are for non-commercial research only; its library code is MIT licensed. |
| [MediaPipe pose_landmarker_heavy](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Shoulder landmarks | The installed MediaPipe package metadata states Apache 2.0 for the package; the licence for the downloaded model bundle is not determinable from that metadata. |
| [MediaPipe selfie_multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | Person and head segmentation | The installed MediaPipe package metadata states Apache 2.0 for the package; the licence for the downloaded model is not determinable from that metadata. |

Libraries include NumPy, SciPy, OpenCV, imageio-ffmpeg (which supplies a static FFmpeg binary with LGPL/GPL build terms), MediaPipe, InsightFace and ONNX Runtime. Each has its own licence and distribution terms.

The implementation uses thin-plate splines for landmark deformation, DIS optical flow for interpolation, and OpenCV inpainting in the retained overlay utilities.

Algorithm references retained by the implementation: Bookstein (1989), thin-plate splines; Kroeger et al. (2016), DIS optical flow; Telea (2004), image inpainting (`overlay.py`).
