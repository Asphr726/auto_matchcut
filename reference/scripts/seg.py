"""Head / person masks (MediaPipe selfie_multiclass) for the user last frame and the movie first frame, design res 1280x720.
classes: 0 bg, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others"""
import sys, json, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
S = sys.argv[1]
opts = vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_path=f"{S}/models/selfie_multiclass_256x256.tflite"),
                                    output_confidence_masks=True, output_category_mask=False)
seg = vision.ImageSegmenter.create_from_options(opts)
P = json.load(open(f"{S}/analysis/align_pts.json"))
def run(img):  # img BGR uint8 -> (6,h,w) float confidences
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return np.stack([m.numpy_view().astype(np.float32).reshape(img.shape[:2]) for m in r.confidence_masks])
imgs = {"u": cv2.imread(f"{S}/frames/v/0235.png"),
        "m": cv2.resize(cv2.imread(f"{S}/frames/m/0001.png")[60:1230, 200:2280], (1280, 720), interpolation=cv2.INTER_AREA)}
out = {}
for key, img in imgs.items():
    H, W = img.shape[:2]
    bb = P[key]["bbox"]; cx = (bb[0] + bb[2]) / 2
    # (a) whole frame padded to square
    pad = (W - H) // 2
    sq = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_REFLECT_101)
    full = run(sq)[:, pad:pad + H]
    # (b) square crop around the head for detail
    x0 = int(np.clip(cx - H / 2, 0, W - H)); crop = run(np.ascontiguousarray(img[:, x0:x0 + H]))
    conf = full.copy(); conf[:, :, x0:x0 + H] = crop
    # feather the seam between crop and full estimates
    head = conf[1] + conf[3]; person = 1 - conf[0]
    cv2.imwrite(f"{S}/seg/{key}_headneck.png", np.clip((head + conf[2]) * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{S}/seg/{key}_head.png", np.clip(head * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{S}/seg/{key}_person.png", np.clip(person * 255, 0, 255).astype(np.uint8))
    vis = img.astype(np.float32).copy()
    vis[..., 2] = np.clip(vis[..., 2] * 0.5 + head * 255 * 0.5, 0, 255)
    vis[..., 1] = np.clip(vis[..., 1] * 0.5 + (person - head).clip(0) * 255 * 0.5, 0, 255)
    cv2.imwrite(f"{S}/seg/{key}_vis.jpg", vis.astype(np.uint8))
    print(key, "head px", int((head > .5).sum()), "person px", int((person > .5).sum()), "crop x0", x0)
