"""Runs ON THE GPU SERVER: foreground (hand + phone) mattes for the phone clip.

    python -m matchcut_edit.portal.remote_matte CLIP.mp4 FPS W H DEDUP_MAD OUT.npz

The clip is decoded exactly like the renderer does it (CFR ``fps`` at WxH, then the
same duplicate-frame removal), so frame indices match the laptop's. Output npz:
``mattes`` (N,H,W) uint8 BiRefNet saliency*255 (prompt-free salient-object
segmentation; the hand-held phone is the salient object), ``dropped``, ``n``.
Shipping the 200 KB clip instead of decoded frames matters: the lab link is slow.
"""
from __future__ import annotations

import sys

import numpy as np


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    clip, fps, w, h, mad, out = argv[0], float(argv[1]), int(argv[2]), int(argv[3]), float(argv[4]), argv[5]
    from matchcut_edit import media, models
    from matchcut_edit.portal.timeline import dedup_frames

    frames, dropped = dedup_frames(media.read_frames(clip, fps, (w, h)), mad)
    m = models.salient_masks(frames, size=1024, batch=4)
    np.savez_compressed(out, mattes=np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8),
                        dropped=np.array(dropped, np.int32), n=np.int32(len(frames)))
    print(f"mattes {m.shape} dropped {dropped} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
