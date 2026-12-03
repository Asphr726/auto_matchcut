"""MediaPipe Face Mesh (Apache-2.0; the model ships inside the pip wheel) on a few
small crops. Standalone script (no package imports) so it can also run in a separate light environment:

    python face_extract.py --images a.jpg b.jpg --out faces.json

Writes {"<image name>": [[x, y], ...] (478 normalised points) or null}.
"""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                         min_detection_confidence=0.4) as fm:
        for p in a.images:
            img = cv2.imread(p)
            r = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) if img is not None else None
            if r is None or not r.multi_face_landmarks:
                res[Path(p).name] = None
            else:
                res[Path(p).name] = [[lm.x, lm.y] for lm in r.multi_face_landmarks[0].landmark]
    Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
