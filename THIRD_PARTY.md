# Third-party components and borrowed ideas

No code was copied from the research repositories below; their *formulations* were
re-implemented. Pretrained weights are used for inference only (no training).

## Pretrained models (run on the GPU server, `src/matchcut_edit/extract.py`)

| Model | Source | License | Used for |
|---|---|---|---|
| DINOv2 ViT-B/14 | `facebook/dinov2-base` (Hugging Face) | Apache-2.0 | patch tokens → semantic layout similarity, cross-scene correspondences, pruning descriptor |
| BiRefNet_lite | `ZhengPeng7/BiRefNet_lite` (Hugging Face, `trust_remote_code`) | MIT | prompt-free salient-object mask = automatic anchor |

## Libraries

numpy, scipy, OpenCV (`opencv-python`), matplotlib, Pillow, imageio-ffmpeg (static FFmpeg
binary, LGPL/GPL FFmpeg build), PyTorch / torchvision, 🤗 transformers, timm, einops, kornia.

## Borrowed ideas (cited, re-implemented)

| Work | What we borrowed | Where |
|---|---|---|
| Wang et al., *Prominent Structures for Video Analysis and Editing*, IEEE TVCG 2021 | structure (edge-band, orientation-aware) correlation for cross-scene graphic match cuts; “zoom then cut” to absorb scale | `features.structure_maps`, `alignment.search_structure`, push-in in `render.a_transforms` |
| Pardo et al., *Learning to Cut by Watching Movies*, ICCV 2021 | ranking a grid of (A out-point, B in-point) pairs | `cut_search.PairAnalysis.search` |
| Chen et al., *Match Cutting*, WACV 2023 (Netflix) | mask-IoU frame-match and flow-direction motion-match heuristics | `alignment.mask_iou`, `cut_search.cost_terms` (`motion_mismatch`) |
| Loy & Zelinsky, *Fast Radial Symmetry for Detecting Points of Interest*, IEEE TPAMI 2003; Hough-gradient circle voting | gradient-direction voting for a symmetry centre (we add tangent-line votes for spokes, a rim-only check against vanishing points, and visible-arc ring coverage) | `features.detect_circle`, `cut_search.circle_anchor`, `alignment.estimate_circle` |
| PySceneDetect AdaptiveDetector | adaptive-ratio shot boundary rule | `shots.detect_shots` |
| Grundmann et al. 2011 / Google AutoFlip | smooth camera path + coverage constraint (heavily simplified) | `camera_path.release_path` |

## Checked and *not* used (see README “Why not …”)

LearningToCut / MovieCuts (checkpoint links return 404), Netflix matchcut repo (only
embeddings for its own films), Prominent Structures (no public code), SAM 3 / DINOv3 (gated
weights), RoMa / LoFTR / LightGlue (same-scene matchers), FILM / RIFE (ghosting across
unrelated scenes), diffusion transition generators (out of scope: they synthesize new footage).
