# Third-party components and borrowed ideas

No code was copied from the works below; their *formulations* were re-implemented.
Pretrained weights are used for inference only (no training), and only by the optional features.

## Optional pretrained models

| Model | Source | License | Used for |
|---|---|---|---|
| MediaPipe Face Mesh | `mediapipe==0.10.14` (PyPI; the face-detection / face-landmark TFLite models ship inside the wheel) | Apache-2.0 | `--face`: eye / nose / mouth correspondences for people (`face_extract.py`) |
| SAM 2.1 Hiera-B+ | `facebook/sam2.1-hiera-base-plus` (Hugging Face) + `sam2==1.1.0` (PyPI, facebookresearch/sam2) | Apache-2.0 | `--sam2`: propagating the given anchor mask through the morph window (`sam2_extract.py`) |

## Libraries

numpy, scipy, OpenCV (`opencv-python`), imageio-ffmpeg (static FFmpeg binary, LGPL/GPL FFmpeg
build); optionally PyTorch / torchvision, huggingface_hub.

## Borrowed ideas (cited, re-implemented)

| Work | What we borrowed | Where |
|---|---|---|
| Liao, Lima, Nehab, Hoppe, Sander, *Semi-Automated Video Morphing*, CGF/EGSR 2014 | correspondences fixed once and propagated in time; both videos keep playing during the morph | `correspondence.py`, `tracking.py`, `timing.py` (their spatiotemporal optimisation is **not** reproduced) |
| Beier & Neely, *Feature-Based Image Metamorphosis*, SIGGRAPH 1992 | warp both images to the intermediate geometry, then cross-dissolve | `foreground.py` |
| CS180 (UC Berkeley) Project 3, face morphing: corresponding points, fixed triangulation, piecewise-affine inverse warping | the core warp (fixed structured / Delaunay mesh, triangle-ID rasterisation + one `cv2.remap`) | `mesh.py` |
| Porter & Duff 1984 (premultiplied alpha compositing); Smith & Blinn 1996 (blue-screen matting) | `Q = I - (1-a)G_clean`, `Q + (1-m)G` in linear light | `compositor.py` |
| Telea 2004 (OpenCV `INPAINT_TELEA`) | residual clean-plate holes and burned-in subtitles | `background.py`, `overlay.py` |
| Lucas-Kanade / Bouguet pyramidal LK, Shi-Tomasi features, Kroeger et al. DIS flow (OpenCV) | within-clip landmark propagation with forward-backward checks | `tracking.py` |
| Bookstein 1989, thin-plate splines | smooth per-step deformation carrying the landmarks | `tracking.py` |
| PySceneDetect AdaptiveDetector | adaptive-ratio shot boundary rule | `shots.py` |
| Grundmann et al. 2011 / Google AutoFlip | smooth camera path with a coverage constraint (heavily simplified) | `camera_path.py` |
