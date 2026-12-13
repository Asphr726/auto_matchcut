"""Full-res morph transition, user clip -> movie clip.
  * user footage decelerates to rest (flow-interpolated speed ramp), movie footage accelerates from rest at the end
  * camera push-in (scale-only spiral similarity) lands exactly on the movie framing
  * head (hair + face) morphs: TPS feature alignment (106 face landmarks, shoulders, head-silhouette rays) + cross-dissolve
  * body, then background, flip over with an organic front spreading out from the head
  * colour grades of the two layers are pulled towards each other around the swap
  * once the movie starts moving, the whole picture follows the movie camera (background similarity track)
usage: morph.py S outdir [options]   -> outdir/0000.png.. + outdir/meta.json
"""
import argparse, json, os, numpy as np, cv2
from scipy.interpolate import RBFInterpolator

ap = argparse.ArgumentParser()
ap.add_argument("S"); ap.add_argument("outdir")
ap.add_argument("--n", type=int, default=52)
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--only", default="", help="comma separated frame indices (preview)")
ap.add_argument("--user-stop", type=float, default=0.28)
ap.add_argument("--cam", default="0.0,0.62")
ap.add_argument("--mu", default="0.22,0.62")
ap.add_argument("--head", default="0.28,0.56")
ap.add_argument("--reveal", default="0.42,0.92")
ap.add_argument("--film-go", default="0.55,1.0")
ap.add_argument("--color-u", default="0.05,0.50")
ap.add_argument("--color-m", default="0.50,1.0")
ap.add_argument("--color-amt", type=float, default=0.6)
ap.add_argument("--soft", type=float, default=0.05)
ap.add_argument("--noise-amp", type=float, default=0.07)
ap.add_argument("--body-pri", type=float, default=0.2)
ap.add_argument("--head-grow", type=float, default=0.05, help="head region dilation, fraction of frame width")
ap.add_argument("--sharpen", type=float, default=0.6)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--sil", type=int, default=1, help="head silhouette correspondences")
ap.add_argument("--film-cam", type=int, default=1)
ap.add_argument("--debug", type=int, default=0)
ap.add_argument("--bg-mode", default="front", choices=["front", "global"], help="global: whole background cross-fades at once")
ap.add_argument("--bg", default="0.50,0.82", help="global background cross-fade window")
ap.add_argument("--bg-blur", type=float, default=0.0, help="peak defocus (output px) of the background during the global cross-fade")
ap.add_argument("--headmask", default="headneck")
ap.add_argument("--valid-feather", type=float, default=30, help="design px; movie layer fades out where it would sample outside the real picture")
ap.add_argument("--warp-mask", type=float, default=60, help="confine the feature warp to the people (+ this many design px); 0 = global")
ap.add_argument("--excl-body", type=float, default=1.0, help="keep the movie body out of the head region")
a = ap.parse_args()
S = a.S
rng_ = lambda s: tuple(float(v) for v in s.split(","))
OW, OH = map(int, a.res.split("x")); DW, DH = 1280, 720; so = OW / DW
N = a.n; dt = 1.0 / 30
smoother = lambda t: t * t * t * (t * (6 * t - 15) + 10)
def ramp(t, r):
    t0, t1 = r; return float(smoother(np.clip((t - t0) / (t1 - t0), 0, 1)))
os.makedirs(a.outdir, exist_ok=True)

# ---------------- geometry -------------------------------------------------------------------------------
P = json.load(open(f"{S}/analysis/align_pts.json"))
Lu = np.array(P["u"]["lmk106"], np.float64); Lm = np.array(P["m"]["lmk106"], np.float64)
bu = np.array(P["u"]["bbox"]); bm = np.array(P["m"]["bbox"])
Bu = np.array([P["u"]["pose_kp"][11][:2], P["u"]["pose_kp"][12][:2]]); Bm = np.array([P["m"]["pose_kp"][11][:2], P["m"]["pose_kp"][12][:2]])
cu = np.array([(bu[0] + bu[2]) / 2, (bu[1] + bu[3]) / 2]); cm = np.array([(bm[0] + bm[2]) / 2, (bm[1] + bm[3]) / 2])
s = float(np.sqrt(((bm[2] - bm[0]) * (bm[3] - bm[1])) / ((bu[2] - bu[0]) * (bu[3] - bu[1]))))
c = (cm - s * cu) / (1 - s)
def Sfrac(e):
    se = s ** e; return np.array([[se, 0, c[0] - se * c[0]], [0, se, c[1] - se * c[1]]])
def apply(M23, X): return X @ M23[:, :2].T + M23[:, 2]
def inv(M23):
    A = np.linalg.inv(M23[:, :2]); return np.hstack([A, (-A @ M23[:, 2])[:, None]])
def comp(A, B):  # A o B
    return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])
I23 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
S1, S1inv = Sfrac(1.0), inv(Sfrac(1.0))

rd = lambda p: cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
Hu0, Hm0 = rd(f"{S}/seg/u_head.png"), rd(f"{S}/seg/m_head.png")       # hair + face (silhouette rays)
Hu, Hm = rd(f"{S}/seg/u_{a.headmask}.png"), rd(f"{S}/seg/m_{a.headmask}.png")
Pu, Pm = rd(f"{S}/seg/u_person.png"), rd(f"{S}/seg/m_person.png")
Bm_body = cv2.erode(np.clip(Pm - Hm, 0, 1), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))   # movie clothes

def ray_pts(mask, ctr, degs):
    out = []
    for dg in degs:
        d = np.array([np.cos(np.radians(dg)), np.sin(np.radians(dg))]); last = None; inside = False; gap = 0
        for r in np.arange(2, 700, 1.0):
            x, y = ctr + r * d
            if not (0 <= x < DW - 1 and 0 <= y < DH - 1): break
            v = mask[int(round(y)), int(round(x))] > 0.5
            if v: last, inside, gap = (x, y), True, 0
            elif inside:
                gap += 1
                if gap > 25: break          # tolerate holes (glasses, ears) inside the head
        out.append(last)
    return out
CU = [Lu, Bu]; CM = [apply(S1inv, Lm), apply(S1inv, Bm)]
if a.sil:
    degs = [-175, -150, -125, -100, -78]
    ru = ray_pts(Hu0, cu, degs); rm = ray_pts(Hm0, cm, degs)
    pu = np.array([p for p, q in zip(ru, rm) if p is not None and q is not None])
    pm = np.array([q for p, q in zip(ru, rm) if p is not None and q is not None])
    print("silhouette pts", len(pu))
    CU.append(pu); CM.append(apply(S1inv, pm))
CU = np.vstack(CU); CM = np.vstack(CM)
ring = []
for x in np.linspace(-0.6 * DW, 1.6 * DW, 15): ring += [[x, -0.6 * DH], [x, 1.6 * DH]]
for y in np.linspace(-0.6 * DH, 1.6 * DH, 11)[1:-1]: ring += [[-0.6 * DW, y], [1.6 * DW, y]]
ring = np.array(ring)

def pix_design(w, h):
    sx = DW / w
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return (X + 0.5) * sx - 0.5, (Y + 0.5) * sx - 0.5
QW, QH = OW // 4, OH // 4
GS = 12; GW, GH = OW // GS, OH // GS
FX, FY = pix_design(OW, OH); QX, QY = pix_design(QW, QH); GX, GY = pix_design(GW, GH)
gridpts = np.stack([GX.ravel(), GY.ravel()], 1).astype(np.float64)
def aff_map(M23, X, Y):
    return (M23[0, 0] * X + M23[0, 1] * Y + M23[0, 2]).astype(np.float32), (M23[1, 0] * X + M23[1, 1] * Y + M23[1, 2]).astype(np.float32)

# ---------------- sources ----------------------------------------------------------------------------------
fsc = OW / 2080.0; pad_o = 195 * fsc; FWp = int(round(2470 * fsc))
assert abs(pad_o - round(pad_o)) < 1e-6, "film pad must be integral at this resolution"
pad_o = int(round(pad_o))
_fc = {}
def film_src(i):  # 60 fps index -> prescaled movie picture (incl. 195 px source margin each side), float32
    if i not in _fc:
        m = cv2.imread(f"{S}/frames/m/{i:04d}.png")[60:1230, 5:2475]
        _fc[i] = cv2.resize(m, (FWp, OH), interpolation=cv2.INTER_AREA).astype(np.float32)
    return _fc[i]
_uc = {}
def user_src(i):
    if i not in _uc: _uc[i] = cv2.imread(f"{S}/frames/v/{i:04d}.png").astype(np.float32)
    return _uc[i]
# unique (24p) movie frames among the 60p screen recording
g8 = lambda i: cv2.resize(cv2.cvtColor(cv2.imread(f"{S}/frames/m/{i:04d}.png")[60:1230, 200:2280], cv2.COLOR_BGR2GRAY), (260, 146), interpolation=cv2.INTER_AREA).astype(np.float32)
uniq = [1]; prev = g8(1); u_of_i = {1: 0}
for i in range(2, 80):
    cur = g8(i)
    if np.abs(cur - prev).mean() > 0.3: uniq.append(i)
    u_of_i[i] = len(uniq) - 1
    prev = cur
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
_flow = {}
def flow_pair(key, A, B, half):
    if key not in _flow:
        ga = cv2.cvtColor(np.clip(A, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(np.clip(B, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if half: ga, gb = cv2.resize(ga, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.resize(gb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        fab, fba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
        if half:
            fab = cv2.resize(fab, (A.shape[1], A.shape[0])) * 2; fba = cv2.resize(fba, (A.shape[1], A.shape[0])) * 2
        _flow[key] = (fab, fba)
    return _flow[key]
def interp(key, A, B, f, half=False):
    if f < 1e-3: return A
    if f > 1 - 1e-3: return B
    fab, fba = flow_pair(key, A, B, half); f = float(f)
    h, w = A.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    Aw = cv2.remap(A, X - f * fab[..., 0], Y - f * fab[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    Bw = cv2.remap(B, X - (1 - f) * fba[..., 0], Y - (1 - f) * fba[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return (1 - f) * Aw + f * Bw
def user_at(tau):  # seconds -> frame (1-based frames at (i-1)/30)
    x = tau * 30 + 1; i0 = int(np.floor(x + 1e-6)); f = x - i0
    if i0 >= 235: return user_src(235)
    return interp(("u", i0), user_src(i0), user_src(i0 + 1), f)
def film_at(T):
    x = T * 24; j0 = int(np.floor(x + 1e-6)); f = x - j0
    return interp(("m", j0), film_src(uniq[j0]), film_src(uniq[j0 + 1]), f, half=True), x

# ---------------- timeline ---------------------------------------------------------------------------------
ts = np.linspace(0, 1, N)
ru = np.array([1 - ramp(t, (0.0, a.user_stop)) for t in ts])
R = ru[:-1].sum(); Rint = int(round(R)); ru *= Rint / R
tau = np.zeros(N); tau[-1] = 234 / 30
for k in range(N - 2, -1, -1): tau[k] = tau[k + 1] - ru[k] * dt
user_last = 235 - Rint - 1
rf = np.array([ramp(t, rng_(a.film_go)) for t in ts])
Tf = np.zeros(N)
for k in range(1, N): Tf[k] = Tf[k - 1] + rf[k - 1] * dt
x_end = Tf[-1] * 24; target_u = int(round(x_end + 0.8))
film_next = min(i for i, u in u_of_i.items() if u == target_u)
print(f"user: clip ends at frame {user_last}, transition starts at frame {235 - Rint} and slows to rest on 235; "
      f"movie: transition ends at t={Tf[-1]:.3f}s (24p unique {Tf[-1]*24:.2f}), clip resumes at 60p frame {film_next}")
need_j = int(np.ceil(Tf[-1] * 24)) + 1
assert need_j < len(uniq), "need more unique movie frames"

# movie camera track (background similarity, unique frame 0 -> j), in design coords
o_vec = np.array([0.5 * so - 0.5 + pad_o, 0.5 * so - 0.5])
Acam = [I23.copy()]
if a.film_cam and need_j > 0:
    pm_fp = cv2.warpAffine(Pm, np.array([[so, 0, o_vec[0]], [0, so, o_vec[1]]], np.float32), (FWp, OH))
    pm_fp = cv2.dilate((pm_fp > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.1 * OW) | 1,) * 2))
    msk = ((1 - pm_fp) * 255).astype(np.uint8)
    orb = cv2.ORB_create(5000)
    g0 = cv2.cvtColor(film_src(uniq[0]).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    k0, d0 = orb.detectAndCompute(g0, msk)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for j in range(1, need_j + 1):
        gj = cv2.cvtColor(film_src(uniq[j]).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        kj, dj = orb.detectAndCompute(gj, msk)
        mt = bf.match(d0, dj)
        p0 = np.float32([k0[m.queryIdx].pt for m in mt]); pj = np.float32([kj[m.trainIdx].pt for m in mt])
        Afp, inl = cv2.estimateAffinePartial2D(p0, pj, method=cv2.RANSAC, ransacReprojThreshold=1.5 * so)
        L = Afp[:, :2]; t = Afp[:, 2]
        Ad = np.hstack([L, ((L @ o_vec + t - o_vec) / so)[:, None]])
        Acam.append(Ad)
        print(f"  cam j={j}: inliers {int(inl.sum())}/{len(mt)} scale {np.sqrt(abs(np.linalg.det(L))):.4f} shift {Ad[:, 2].round(1)}")
else:
    Acam += [I23.copy()] * need_j
def cam_at(x):
    j0 = int(np.floor(x + 1e-6)); f = x - j0
    if j0 + 1 >= len(Acam): return Acam[-1]
    return (1 - f) * Acam[j0] + f * Acam[j0 + 1]

# ---------------- colour --------------------------------------------------------------------------------------
def to_lab(img): return cv2.cvtColor(np.clip(img / 255, 0, 1).astype(np.float32), cv2.COLOR_BGR2LAB)
def stats(img):
    l = to_lab(img).reshape(-1, 3); return l.mean(0), l.std(0)
st_u = stats(user_src(235)); st_m = stats(film_src(1)[:, pad_o:pad_o + OW])
def transfer(img, src, dst, amt):
    if amt <= 1e-3: return img
    lab = to_lab(img); ratio = np.clip(dst[1] / src[1], [0.7, 0.9, 0.9], [1.4, 1.1, 1.1])
    lab = lab * (1 - amt) + ((lab - src[0]) * ratio + dst[0]) * amt
    return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255
print("lab user", st_u[0].round(1), st_u[1].round(1), " movie", st_m[0].round(1), st_m[1].round(1))

rng = np.random.default_rng(a.seed)
NOISE = cv2.GaussianBlur(rng.standard_normal((QH, QW)).astype(np.float32), (0, 0), 55 * QW / DW)
NOISE /= np.abs(NOISE).max() + 1e-6
diag = np.hypot(DW, DH)
dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(a.head_grow * QW) | 1),) * 2)

if a.warp_mask > 0:   # warp only where either person is (in user-normalised coords), background stays put
    Pm_u = cv2.warpAffine(np.maximum(Pm, Hm), S1inv.astype(np.float32), (DW, DH))
    Mu = (np.maximum(np.maximum(Pu, Hu), Pm_u) > 0.4).astype(np.float32)
    r_ = int(a.warp_mask) | 1
    Mu = cv2.GaussianBlur(cv2.dilate(Mu, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_, r_))), (0, 0), a.warp_mask * 0.6)
only = set(int(v) for v in a.only.split(",")) if a.only else None
meta = dict(n=N, user_last=user_last, user_first_in_transition=235 - Rint, film_next=film_next, tau=tau.tolist(), Tf=Tf.tolist(), res=[OW, OH])
for k in range(N):
    if only is not None and k not in only: continue
    t = ts[k]
    e = ramp(t, rng_(a.cam)); mu = ramp(t, rng_(a.mu)); wh = ramp(t, rng_(a.head)); wr = ramp(t, rng_(a.reveal))
    Acur = cam_at(Tf[k] * 24)
    Mtot = comp(Acur, Sfrac(e)); Minv = inv(Mtot)        # q (user-normalised) -> design
    G = CU + mu * (CM - CU)
    ctrl = np.vstack([G, ring])
    qg = apply(Minv, gridpts)
    dU = RBFInterpolator(ctrl, np.vstack([CU - G, 0 * ring]), kernel="thin_plate_spline", smoothing=2.0)(qg)
    dM = RBFInterpolator(ctrl, np.vstack([CM - G, 0 * ring]), kernel="thin_plate_spline", smoothing=2.0)(qg)
    if a.warp_mask > 0:
        mq = cv2.remap(Mu, qg[:, 0].reshape(GH, GW).astype(np.float32), qg[:, 1].reshape(GH, GW).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1, 1)
        dU = dU * mq; dM = dM * mq
    def maps(X, Y, w, h):
        qx, qy = aff_map(Minv, X, Y)
        ux = qx + cv2.resize(dU[:, 0].reshape(GH, GW).astype(np.float32), (w, h)); uy = qy + cv2.resize(dU[:, 1].reshape(GH, GW).astype(np.float32), (w, h))
        mx = qx + cv2.resize(dM[:, 0].reshape(GH, GW).astype(np.float32), (w, h)); my = qy + cv2.resize(dM[:, 1].reshape(GH, GW).astype(np.float32), (w, h))
        p1x, p1y = S1[0, 0] * mx + S1[0, 2], S1[1, 1] * my + S1[1, 2]          # movie frame-1 design coords
        pTx = Acur[0, 0] * p1x + Acur[0, 1] * p1y + Acur[0, 2]; pTy = Acur[1, 0] * p1x + Acur[1, 1] * p1y + Acur[1, 2]
        return tuple(v.astype(np.float32) for v in (ux, uy, p1x, p1y, pTx, pTy))
    ux, uy, p1x, p1y, pTx, pTy = maps(FX, FY, OW, OH)
    # layers
    Usrc = user_at(tau[k])
    Iu = cv2.remap(Usrc, ux, uy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    if a.sharpen > 0 and e > 0.02:
        Iu = Iu + a.sharpen * e * (Iu - cv2.GaussianBlur(Iu, (0, 0), 1.2 * so * s ** e / 1.5))
    Fsrc, _ = film_at(Tf[k])
    Im = cv2.remap(Fsrc, ((pTx + 0.5) * so - 0.5 + pad_o).astype(np.float32), ((pTy + 0.5) * so - 0.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    Iu = transfer(Iu, st_u, st_m, a.color_amt * ramp(t, rng_(a.color_u)))
    Im = transfer(Im, st_m, st_u, a.color_amt * (1 - ramp(t, rng_(a.color_m))))
    # weights at quarter res
    qux, quy, qp1x, qp1y, qpTx, qpTy = maps(QX, QY, QW, QH)
    mx_ = 195 / 1.625                                       # real movie picture extends this far beyond the 16:9 crop (design px)
    dist_in = np.minimum(np.minimum(qpTx + mx_, DW + mx_ - qpTx), np.minimum(qpTy, DH - qpTy))
    zv = np.clip(dist_in / a.valid_feather + 1, 0, 1); valid = zv * zv * (3 - 2 * zv)   # 1 inside, fades over feather px outside
    hu = cv2.remap(Hu, qux, quy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    hm = cv2.remap(Hm, qp1x, qp1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pu = cv2.remap(Pu, qux, quy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pm = cv2.remap(Pm, qp1x, qp1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    head = cv2.GaussianBlur(cv2.dilate(np.maximum(hu, hm), dil), (0, 0), 0.012 * QW)
    bm_ = cv2.remap(Bm_body, qp1x, qp1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    bm_ = cv2.GaussianBlur(bm_, (0, 0), 0.006 * QW)
    Wh = wh * np.clip(head, 0, 1) * (1 - a.excl_body * np.clip(bm_, 0, 1))
    pers = cv2.GaussianBlur(np.maximum(pu, pm), (0, 0), 0.015 * QW)
    hc = apply(Mtot, G[:106].mean(0, keepdims=True))[0] * QW / DW
    yy, xx = np.mgrid[0:QH, 0:QW].astype(np.float32)
    d = np.hypot(xx - hc[0], yy - hc[1]) * (DW / QW) / diag + NOISE * a.noise_amp - a.body_pri * pers
    dmin, dmax = float(d.min()), float(d.max())
    front = dmin - a.soft + wr * (dmax - dmin + 2 * a.soft)
    z = np.clip((front - d) / a.soft, 0, 1); Wr = z * z * (3 - 2 * z)
    if a.bg_mode == "global":
        wg = ramp(t, rng_(a.bg))
        Wq = np.maximum(np.maximum(Wh, Wr * np.clip(pers, 0, 1)), wg) * valid
    else:
        Wq = np.maximum(Wh, Wr) * valid
    Wf = cv2.resize(Wq, (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
    if a.bg_mode == "global" and a.bg_blur > 0:
        b0, b1 = rng_(a.bg); pad_ = 0.12 * (b1 - b0)
        bt = ramp(t, (b0 - pad_, (b0 + b1) / 2)) * (1 - ramp(t, ((b0 + b1) / 2, b1 + pad_)))   # 0 -> 1 -> 0
        if bt > 0.01:
            sig = a.bg_blur * bt
            bgm = cv2.resize(1 - np.clip(pers * 1.3, 0, 1), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
            Iu = Iu * (1 - bgm) + cv2.GaussianBlur(Iu, (0, 0), sig) * bgm
            Im = Im * (1 - bgm) + cv2.GaussianBlur(Im, (0, 0), sig) * bgm
    out = Iu * (1 - Wf) + Im * Wf
    cv2.imwrite(os.path.join(a.outdir, f"{k:04d}.png"), np.clip(out + 0.5, 0, 255).astype(np.uint8))
    if a.debug:
        cv2.imwrite(os.path.join(a.outdir, f"w{k:04d}.png"), (Wq * 255).astype(np.uint8))
        if a.debug > 1:
            cv2.imwrite(os.path.join(a.outdir, f"u{k:04d}.png"), np.clip(Iu, 0, 255).astype(np.uint8))
            cv2.imwrite(os.path.join(a.outdir, f"m{k:04d}.png"), np.clip(Im, 0, 255).astype(np.uint8))
    print(f"k={k:2d} t={t:.3f} e={e:.2f} mu={mu:.2f} head={wh:.2f} rev={wr:.2f} tau={tau[k]*30+1:.2f} film={Tf[k]*24:.2f} W~{float(Wq.mean()):.2f}", flush=True)
json.dump(meta, open(os.path.join(a.outdir, "meta.json"), "w"))
