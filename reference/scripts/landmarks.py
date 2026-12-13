import sys, json, glob, os, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
S = sys.argv[1]
def mk_face():
    o = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=f"{S}/models/face_landmarker.task"),
        running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.2, min_face_presence_confidence=0.2,
        output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(o)
def mk_pose():
    o = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=f"{S}/models/pose_landmarker_heavy.task"),
        running_mode=vision.RunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=0.2)
    return vision.PoseLandmarker.create_from_options(o)
face, pose = mk_face(), mk_pose()
def run(img_bgr):
    h, w = img_bgr.shape[:2]
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    fr = face.detect(mpimg); pr = pose.detect(mpimg)
    out = {"w": w, "h": h}
    if fr.face_landmarks:
        out["face"] = [[p.x * w, p.y * h, p.z * w] for p in fr.face_landmarks[0]]
        out["face_mat"] = np.array(fr.facial_transformation_matrixes[0]).tolist()
    if pr.pose_landmarks:
        out["pose"] = [[p.x * w, p.y * h, p.visibility] for p in pr.pose_landmarks[0]]
    return out
res = {}
# user video: all frames, 1280x720
for f in sorted(glob.glob(f"{S}/frames/v/*.png")):
    i = int(os.path.basename(f)[:4]); res[f"v{i}"] = run(cv2.imread(f))
# movie: content crop rows 60..1229 full width, downscale x0.5 for speed then rescale coords
for f in sorted(glob.glob(f"{S}/frames/m/*.png"))[:180]:
    i = int(os.path.basename(f)[:4]); im = cv2.imread(f)[60:1230]
    r = run(im)
    res[f"m{i}"] = r
json.dump(res, open(f"{S}/analysis/landmarks.json", "w"))
for k in ["v200", "v235", "m1", "m30", "m60", "m120"]:
    r = res[k]; print(k, "face" in r, "pose" in r)
