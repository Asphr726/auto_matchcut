"""Build fixtures/analysis/align_pts.json: insightface buffalo_l (bbox, 5 kps, 2d106, 3d68, pose) on the two key frames
(user frame 235, movie frame 1 cropped to x 200..2280 of the 1170-row picture and resized to 1280x720) + MediaPipe pose
keypoints (shoulders = 11/12) taken from analysis/landmarks.json (written by landmarks.py).
usage: align_pts.py S   (S/models/insightface/models/buffalo_l must exist; pip install insightface onnxruntime)"""
import sys, json, cv2
from insightface.app import FaceAnalysis
S = sys.argv[1]
app = FaceAnalysis(name="buffalo_l", root=f"{S}/models/insightface", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "landmark_2d_106", "landmark_3d_68"])
app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.3)
u = cv2.imread(f"{S}/frames/v/0235.png")
m = cv2.resize(cv2.imread(f"{S}/frames/m/0001.png")[60:1230, 200:2280], (1280, 720), interpolation=cv2.INTER_AREA)
# NB: the original run fed q95 4:4:4 JPEG copies of these two frames; landmark differences are sub-pixel
fu, fm = app.get(u)[0], app.get(m)[0]
out = {}
for name, f in [("u", fu), ("m", fm)]:
    out[name] = {"bbox": f.bbox.tolist(), "kps": f.kps.tolist(), "lmk106": f.landmark_2d_106.tolist(),
                 "lmk68": f.landmark_3d_68[:, :2].tolist(), "pose": f.pose.tolist()}
r = json.load(open(f"{S}/analysis/landmarks.json"))
sc = 1280 / 2080
out["u"]["pose_kp"] = [[p[0], p[1], p[2]] for p in r["v235"]["pose"]]
out["m"]["pose_kp"] = [[(p[0] - 200) * sc, p[1] * sc, p[2]] for p in r["m1"]["pose"]]
json.dump(out, open(f"{S}/analysis/align_pts.json", "w"))
