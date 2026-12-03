"""Propagate one anchor mask through a frame window with SAM 2.1 (optional adapter).

Usage (run by ``sam2_masks.py``, locally or on the host set in ``backend.py``):
    python sam2_extract.py --frames DIR --mask anchor.png --anchor K --out masks.npz

DIR holds 00000.jpg ... (the canvas-space window); an .mp4 of the window is also accepted. Model: facebook/sam2.1-hiera-base-plus
(Apache-2.0), downloaded from the Hugging Face Hub on first use.
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="JPEG directory, or an .mp4 that is unpacked into one")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--anchor", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/sam2.1-hiera-base-plus")
    a = ap.parse_args(argv)
    import cv2
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    if a.frames.endswith(".mp4"):  # compact transport: unpack to the JPEG folder SAM 2 expects
        d = a.frames[:-4] + "_jpg"
        os.makedirs(d, exist_ok=True)
        cap = cv2.VideoCapture(a.frames)
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            cv2.imwrite(os.path.join(d, f"{i:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            i += 1
        a.frames = d
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pred = SAM2VideoPredictor.from_pretrained(a.model, device=dev)
    m = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE) > 127
    n = len([f for f in os.listdir(a.frames) if f.endswith(".jpg")])
    out = np.zeros((n, *m.shape), np.uint8)
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        state = pred.init_state(video_path=a.frames)
        pred.add_new_mask(state, frame_idx=a.anchor, obj_id=1, mask=m)
        for reverse in (False, True):
            for fi, _, logits in pred.propagate_in_video(state, start_frame_idx=a.anchor, reverse=reverse):
                mm = (logits[0, 0] > 0).float().cpu().numpy()
                if mm.shape != m.shape:
                    mm = cv2.resize(mm, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
                out[fi] = (mm > 0.5).astype(np.uint8) * 255
    out[a.anchor] = m.astype(np.uint8) * 255
    np.savez_compressed(a.out, masks=out, frame_indices=np.arange(n))
    print(f"saved {a.out}: {n} masks")


if __name__ == "__main__":
    main()
