"""Constrained cross-scene similarity alignment ``R`` (canvas -> canvas).

Coordinate frames
-----------------
* Output canvas: ``W x H`` (e.g. 1280x720). A is shown on the canvas through
  ``base_a`` (cover fit) and stays unchanged at the cut.
* B is shown through ``R @ base_b``; ``R`` is the alignment we estimate (a similarity
  acting on canvas pixels). ``R = I`` means "B in its native (cover-fit) framing".
* Analysis happens on low-res copies: A's structure maps are rendered *in canvas
  space* at ``c = analysis_width / W``; B's maps stay in B's own (low-res) pixel space
  and are warped per hypothesis. B's cover-fit crop slack (e.g. 2.35:1 -> 16:9) is
  therefore available as free translation range.

Estimators (no raw-pixel ECC/SIFT across unrelated worlds, spec §4):
* ``structure``: exhaustive search over (log s, theta) x FFT-free translation
  correlation of orientation-split structure band maps (Wang et al.-style).
* ``semantic``: DINOv2 patch mutual nearest neighbours -> RANSAC similarity
  (``cv2.estimateAffinePartial2D``), only when features exist.
* ``mask``: salient-mask moments (centroid, sqrt area ratio, principal axis).
All candidates are scored by one objective and the best feasible one is refined with
Nelder-Mead and clamped to the transform bounds + full-coverage constraint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import minimize

from . import geometry as G


@dataclass
class AlignBounds:
    min_scale: float = 0.8
    max_scale: float = 1.25
    max_rot_deg: float = 8.0
    max_shift_frac: float = 0.25  # of canvas width/height (search range)
    max_push_in: float = 1.2      # max shared zoom of A's end + B's start ("zoom then cut") to hide borders
    anchor_max_scale: float | None = None  # wider scale bound used only when both frames have a reliable circle anchor


@dataclass
class FrameFeats:
    """Per-frame analysis data for one side.

    For A everything is already in *canvas analysis space*; for B in B's own low-res
    pixel space (``to_canvas`` maps that space to full-res canvas pixels for R=I).
    """
    smaps: np.ndarray                 # (K,h,w) structure band maps
    to_canvas: np.ndarray             # 2x3: this frame's pixel space -> full-res canvas (R = I)
    wh: tuple[int, int]               # (w,h) of this pixel space
    dino: np.ndarray | None = None    # (gh,gw,C) normalised patch tokens over this pixel space
    mask: np.ndarray | None = None    # (h,w) float [0,1] salient anchor mask, if reliable
    weight: np.ndarray | None = None  # (h,w) optional ignore-region weights
    circle: dict | None = None        # reliable circular anchor {center:(x,y), radius} in this pixel space


@dataclass
class AlignResult:
    R: np.ndarray
    method: str
    score: float
    terms: dict = field(default_factory=dict)
    feasible: bool = True
    notes: list = field(default_factory=list)


class Aligner:
    def __init__(self, canvas_wh, analysis_scale: float, bounds: AlignBounds | None = None,
                 weights: dict | None = None):
        self.W, self.H = canvas_wh
        self.c = analysis_scale  # canvas full-res -> analysis px
        self.aw, self.ah = int(round(self.W * self.c)), int(round(self.H * self.c))
        self.b = bounds or AlignBounds()
        self.w = {"structure": 0.5, "semantic": 0.3, "mask": 0.2, "circle": 0.5, **(weights or {})}
        self.pen_w = 0.06

    # ------------------------------------------------------------------ helpers
    def _b_to_an(self, R, fb: FrameFeats) -> np.ndarray:
        """B pixel space -> canvas analysis space for alignment R."""
        return G.compose(G.similarity(math.log(self.c)), R, fb.to_canvas)

    @property
    def center(self):
        return ((self.W - 1) / 2.0, (self.H - 1) / 2.0)

    def push_needed(self, R, fb: FrameFeats) -> float:
        """Shared zoom Z >= 1 (about the canvas centre, applied to A's end and to B) that
        makes ``Z @ R`` cover the canvas. inf if impossible."""
        return G.min_cover_zoom(G.compose(R, fb.to_canvas), fb.wh, (self.W, self.H), self.center,
                                max_zoom=max(1.0, self.b.max_push_in) * 1.5)

    def feasible(self, R, fb: FrameFeats) -> tuple[bool, float]:
        """(ok, push): within scale/rotation bounds and coverable with push <= max_push_in."""
        p = G.SimParams.of(R)
        s = math.exp(p.log_s)
        z = self.push_needed(R, fb)
        ok = (self.b.min_scale - 1e-6 <= s <= self.b.max_scale + 1e-6
              and abs(math.degrees(p.theta)) <= self.b.max_rot_deg + 1e-6
              and z <= self.b.max_push_in + 1e-6)
        return ok, z

    def penalty(self, R, push: float = 1.0) -> dict:
        p = G.SimParams.of(R)
        c0 = np.array([self.W / 2, self.H / 2])
        d = np.linalg.norm(G.apply(R, [c0])[0] - c0) / (0.5 * math.hypot(self.W, self.H))
        ls_max = max(abs(math.log(self.b.max_scale)), abs(math.log(self.b.min_scale)), 1e-6)
        sc = min(1.0, abs(p.log_s) / ls_max)
        rot = min(1.0, abs(math.degrees(p.theta)) / max(self.b.max_rot_deg, 1e-6))
        tr = min(1.0, d / 0.5)
        pm = math.log(max(self.b.max_push_in, 1.0 + 1e-6))
        pu = min(1.0, math.log(max(push, 1.0)) / pm) if math.isfinite(push) else 1.0
        return {"scale": sc, "rotation": rot, "translation": tr, "push_in": pu,
                "total": 0.4 * sc + 0.15 * rot + 0.25 * tr + 0.2 * pu}

    # --------------------------------------------------------------- similarity terms
    def structure_score(self, R, fa: FrameFeats, fb: FrameFeats) -> float:
        M = self._b_to_an(R, fb)
        K = fa.smaps.shape[0]
        wa = fa.smaps if fa.weight is None else fa.smaps * fa.weight[None]
        num = 0.0
        eb = 0.0
        bsrc = fb.smaps if fb.weight is None else fb.smaps * fb.weight[None]
        for k in range(K):
            bk = cv2.warpAffine(bsrc[k], M, (self.aw, self.ah), flags=cv2.INTER_LINEAR, borderValue=0)
            num += float((wa[k] * bk).sum())
            eb += float((bk * bk).sum())
        ea = float((wa * wa).sum())
        return num / (math.sqrt(ea * eb) + 1e-9)

    def semantic_score(self, R, fa: FrameFeats, fb: FrameFeats) -> float | None:
        if fa.dino is None or fb.dino is None:
            return None
        gh, gw, C = fa.dino.shape
        # token centres of A in full-res canvas px
        ys = (np.arange(gh) + 0.5) / gh * self.H
        xs = (np.arange(gw) + 0.5) / gw * self.W
        X, Y = np.meshgrid(xs, ys)
        Pc = np.stack([X.ravel(), Y.ravel()], 1)
        # A tokens computed on A's own pixel space; map canvas -> A space only if A space != canvas
        Pb = G.apply(G.invert(G.compose(R, fb.to_canvas)), Pc)  # B pixel space
        bh, bw = fb.dino.shape[:2]
        u = Pb[:, 0] / fb.wh[0] * bw - 0.5
        v = Pb[:, 1] / fb.wh[1] * bh - 0.5
        valid = (u >= -0.5) & (u <= bw - 0.5) & (v >= -0.5) & (v <= bh - 0.5)
        if valid.sum() < 0.3 * len(valid):
            return 0.0
        mapx = u.reshape(gh, gw).astype(np.float32)
        mapy = v.reshape(gh, gw).astype(np.float32)
        Bs = np.stack([cv2.remap(fb.dino[..., k], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                       for k in range(C)], -1)
        Bs /= np.linalg.norm(Bs, axis=-1, keepdims=True) + 1e-9
        cos = (fa.dino * Bs).sum(-1).ravel()[valid]
        return float(cos.mean())

    def mask_iou(self, R, fa: FrameFeats, fb: FrameFeats) -> float | None:
        if fa.mask is None or fb.mask is None:
            return None
        M = self._b_to_an(R, fb)
        mb = cv2.warpAffine(fb.mask, M, (self.aw, self.ah), flags=cv2.INTER_LINEAR, borderValue=0)
        a = fa.mask > 0.5
        b = mb > 0.5
        u = (a | b).sum()
        return float((a & b).sum() / u) if u else 0.0

    @staticmethod
    def circle_canvas(f: FrameFeats):
        """(centre (2,), radius) of f's circle anchor in full-res canvas px at R = I."""
        if f.circle is None:
            return None
        c = G.apply(f.to_canvas, [f.circle["center"]])[0]
        return c, f.circle["radius"] * math.exp(G.SimParams.of(f.to_canvas).log_s)

    def circle_score(self, R, fa: FrameFeats, fb: FrameFeats) -> float | None:
        """Concentricity (+ size agreement) of the two circle anchors after alignment, in [0, 1]."""
        ca, cb = self.circle_canvas(fa), self.circle_canvas(fb)
        if ca is None or cb is None:
            return None
        p = G.SimParams.of(R)
        d = np.linalg.norm(G.apply(R, [cb[0]])[0] - ca[0]) / (0.04 * math.hypot(self.W, self.H))
        dr = (math.log(cb[1] * math.exp(p.log_s) / ca[1])) / 0.3
        return float(0.75 * math.exp(-d * d) + 0.25 * math.exp(-dr * dr))

    def evaluate(self, R, fa: FrameFeats, fb: FrameFeats) -> dict:
        st = self.structure_score(R, fa, fb)
        se = self.semantic_score(R, fa, fb)
        mi = self.mask_iou(R, fa, fb)
        ci = self.circle_score(R, fa, fb)
        terms = {"structure": st, "semantic": se, "mask_iou": mi, "circle": ci}
        parts = [("structure", st), ("semantic", se), ("mask", mi), ("circle", ci)]
        num = sum(self.w[k] * v for k, v in parts if v is not None)
        den = sum(self.w[k] for k, v in parts if v is not None)
        sim = num / den
        ok, push = self.feasible(R, fb)
        pen = self.penalty(R, push)
        terms.update({"similarity": sim, "penalty": pen, "push_in": push if math.isfinite(push) else None,
                      "feasible": ok, "objective": sim - self.pen_w * pen["total"]})
        return terms

    # ------------------------------------------------------------------ estimators
    def search_structure(self, fa: FrameFeats, fb: FrameFeats, res: float = 1.0,
                         n_scale: int = 5, rots_deg=(-4.0, 0.0, 4.0), topk: int = 3) -> list[AlignResult]:
        """Grid over (log s, theta); translation by correlation; coverage-feasible only."""
        K = fa.smaps.shape[0]
        A = fa.smaps if fa.weight is None else fa.smaps * fa.weight[None]
        Bsrc = fb.smaps if fb.weight is None else fb.smaps * fb.weight[None]
        if res != 1.0:
            # sample A exactly like B (pure scaling through warpAffine) to avoid a half-pixel bias
            Sd = np.array([[res, 0, 0], [0, res, 0]], np.float64)
            hs, ws = int(round(A.shape[1] * res)), int(round(A.shape[2] * res))
            A = np.stack([cv2.warpAffine(cv2.GaussianBlur(a, (0, 0), 0.5 / res), Sd, (ws, hs), flags=cv2.INTER_LINEAR)
                          for a in A])
        h, w = A.shape[1:]
        cr = self.c * res  # full canvas -> search px
        mx, my = int(self.b.max_shift_frac * w), int(self.b.max_shift_frac * h)
        a_norm = math.sqrt(float((A * A).sum())) + 1e-9
        ls_grid = np.linspace(math.log(self.b.min_scale), math.log(self.b.max_scale), n_scale)
        ls_grid = np.unique(np.round(np.concatenate([ls_grid, [0.0]]), 9))
        ctr = (self.W / 2.0, self.H / 2.0)
        cands = []
        # translation grid (full-res canvas px) for feasibility masks
        us = np.arange(2 * mx + 1)
        vs = np.arange(2 * my + 1)
        U, V = np.meshgrid(us, vs)
        T_full = np.stack([(mx - U) / cr, (my - V) / cr], -1)  # (2my+1, 2mx+1, 2)
        zc = 1.0 / max(1.0, self.b.max_push_in)
        cx, cy = self.center
        corners = np.array([[cx + (x - cx) * zc, cy + (y - cy) * zc]
                            for x, y in [[0, 0], [self.W - 1, 0], [0, self.H - 1], [self.W - 1, self.H - 1]]],
                           np.float64)
        for ls in ls_grid:
            for th in rots_deg:
                if abs(th) > self.b.max_rot_deg:
                    continue
                R0 = G.similarity_about(ctr, ls, math.radians(th))
                M0 = G.compose(R0, fb.to_canvas)
                Minv = G.invert(M0)
                # feasibility of each translation: all canvas corners must map inside B
                feas = np.ones(U.shape, bool)
                for q in corners:
                    P = q[None, None, :] - T_full
                    Q = P @ Minv[:, :2].T + Minv[:, 2]
                    feas &= G._src_inside(Q, fb.wh, 1e-6)
                if not feas.any():
                    continue
                Mext = G.compose(G.similarity(0, 0, mx, my), G.similarity(math.log(cr)), M0)
                ext = np.stack([cv2.warpAffine(Bsrc[k], Mext, (w + 2 * mx, h + 2 * my), flags=cv2.INTER_LINEAR,
                                               borderValue=0) for k in range(K)])
                corr = sum(cv2.matchTemplate(ext[k], A[k], cv2.TM_CCORR) for k in range(K))
                e2 = (ext * ext).sum(0)
                ii = cv2.integral(e2.astype(np.float64))
                E = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
                ncc = corr / (a_norm * np.sqrt(np.maximum(E, 0)) + 1e-9)
                ncc = np.where(feas, ncc, -np.inf)
                vi, ui = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
                best = float(ncc[vi, ui])
                if not np.isfinite(best):
                    continue
                # sub-pixel parabola refinement
                du = dv = 0.0
                if 0 < ui < ncc.shape[1] - 1 and np.isfinite(ncc[vi, ui - 1]) and np.isfinite(ncc[vi, ui + 1]):
                    l, c_, r = ncc[vi, ui - 1], ncc[vi, ui], ncc[vi, ui + 1]
                    den = l - 2 * c_ + r
                    du = 0.5 * (l - r) / den if abs(den) > 1e-12 else 0.0
                if 0 < vi < ncc.shape[0] - 1 and np.isfinite(ncc[vi - 1, ui]) and np.isfinite(ncc[vi + 1, ui]):
                    l, c_, r = ncc[vi - 1, ui], ncc[vi, ui], ncc[vi + 1, ui]
                    den = l - 2 * c_ + r
                    dv = 0.5 * (l - r) / den if abs(den) > 1e-12 else 0.0
                t = ((mx - (ui + du)) / cr, (my - (vi + dv)) / cr)
                R = G.compose(G.similarity(0, 0, *t), R0)
                cands.append(AlignResult(R=R, method="structure", score=best, terms={"structure_search_ncc": best}))
        cands.sort(key=lambda r: -r.score)
        return cands[:topk]

    def estimate_semantic(self, fa: FrameFeats, fb: FrameFeats, min_sim: float = 0.35) -> AlignResult | None:
        if fa.dino is None or fb.dino is None:
            return None
        gh, gw, C = fa.dino.shape
        bh, bw = fb.dino.shape[:2]
        Fa = fa.dino.reshape(-1, C)
        Fb = fb.dino.reshape(-1, C)
        S = Fa @ Fb.T
        nn_ab = S.argmax(1)
        nn_ba = S.argmax(0)
        idx_a = np.arange(len(Fa))
        mutual = nn_ba[nn_ab] == idx_a
        good = mutual & (S[idx_a, nn_ab] > min_sim)
        if fa.mask is not None and fb.mask is not None:
            ma = cv2.resize(fa.mask, (gw, gh), interpolation=cv2.INTER_AREA).ravel() > 0.3
            mb = cv2.resize(fb.mask, (bw, bh), interpolation=cv2.INTER_AREA).ravel() > 0.3
            good &= ma & mb[nn_ab]
        if good.sum() < 6:
            return None
        ia = idx_a[good]
        ib = nn_ab[good]
        pa = np.stack([(ia % gw + 0.5) / gw * self.W, (ia // gw + 0.5) / gh * self.H], 1)
        pb_pix = np.stack([(ib % bw + 0.5) / bw * fb.wh[0], (ib // bw + 0.5) / bh * fb.wh[1]], 1)
        pb = G.apply(fb.to_canvas, pb_pix)  # B tokens in canvas (R = I)
        thr = 1.5 * self.W / gw
        M, inl = cv2.estimateAffinePartial2D(pb.astype(np.float32), pa.astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=thr, maxIters=4000, confidence=0.995)
        if M is None:
            return None
        ratio = float(inl.mean())
        return AlignResult(R=M.astype(np.float64), method="semantic", score=ratio,
                           terms={"semantic_inlier_ratio": ratio, "n_matches": int(good.sum())})

    def estimate_mask(self, fa: FrameFeats, fb: FrameFeats) -> AlignResult | None:
        if fa.mask is None or fb.mask is None:
            return None
        # A mask in canvas analysis px; B mask rendered into canvas analysis px at R = I
        mb = cv2.warpAffine(fb.mask, self._b_to_an(G.identity(), fb), (self.aw, self.ah), borderValue=0)
        ma = fa.mask
        ka, kb = cv2.moments((ma > 0.5).astype(np.uint8)), cv2.moments((mb > 0.5).astype(np.uint8))
        if ka["m00"] < 4 or kb["m00"] < 4:
            return None
        ca = np.array([ka["m10"] / ka["m00"], ka["m01"] / ka["m00"]]) / self.c
        cb = np.array([kb["m10"] / kb["m00"], kb["m01"] / kb["m00"]]) / self.c
        s = math.sqrt(ka["m00"] / kb["m00"])

        def axis(k):
            mu20, mu02, mu11 = k["mu20"] / k["m00"], k["mu02"] / k["m00"], k["mu11"] / k["m00"]
            ang = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
            ev = np.linalg.eigvalsh([[mu20, mu11], [mu11, mu02]])
            ecc = 1 - ev[0] / max(ev[1], 1e-9)
            return ang, ecc

        (aa, ea), (ab, eb) = axis(ka), axis(kb)
        th = 0.0
        if ea > 0.3 and eb > 0.3:  # only trust orientation for clearly elongated shapes
            th = (aa - ab + math.pi / 2) % math.pi - math.pi / 2
            if abs(math.degrees(th)) > self.b.max_rot_deg:  # axes disagree a lot -> different shapes, not a tilt
                th = 0.0
        R = G.compose(G.similarity(0, 0, *ca), G.similarity(math.log(s), th), G.similarity(0, 0, *(-cb)))
        return AlignResult(R=R, method="mask", score=0.0, terms={"mask_scale": s, "mask_theta_deg": math.degrees(th)})

    def estimate_circle(self, fa: FrameFeats, fb: FrameFeats) -> AlignResult | None:
        """Circle anchor: hub onto hub, radius ratio -> uniform scale, no rotation."""
        ca, cb = self.circle_canvas(fa), self.circle_canvas(fb)
        if ca is None or cb is None:
            return None
        s = ca[1] / cb[1]
        R = G.compose(G.similarity(0, 0, *ca[0]), G.similarity(math.log(s)), G.similarity(0, 0, *(-cb[0])))
        return AlignResult(R=R, method="circle", score=1.0,
                           terms={"circle_scale": s, "circle_a": [*ca[0].tolist(), ca[1]],
                                  "circle_b": [*cb[0].tolist(), cb[1]], "pivot": tuple(ca[0].tolist())})

    # ------------------------------------------------------------------ main entry
    def clamp(self, R, fb: FrameFeats, pivot=None) -> tuple[np.ndarray, list[str]]:
        notes = []
        p = G.SimParams.of(R)
        ls = float(np.clip(p.log_s, math.log(self.b.min_scale), math.log(self.b.max_scale)))
        mr = math.radians(self.b.max_rot_deg)
        th = float(np.clip(p.theta, -mr, mr))
        if ls != p.log_s or th != p.theta:
            notes.append("clamped scale/rotation to bounds")
            piv = np.array(pivot if pivot is not None else (self.W / 2, self.H / 2))
            # keep the image of the pivot's pre-image fixed
            src = G.apply(G.invert(R), [piv])[0]
            S = G.similarity(ls, th)
            t = piv - G.apply(S, [src])[0]
            R = G.similarity(ls, th, *t)
        return R, notes

    def refine(self, R, fa, fb, iters: int = 60) -> np.ndarray:
        ctr = (self.W / 2, self.H / 2)

        def make(x):
            return G.compose(G.similarity(0, 0, x[2] * self.W * 0.05, x[3] * self.H * 0.05),
                             G.similarity_about(ctr, x[0] * 0.05, math.radians(x[1] * 2.0)), R)

        def f(x):
            R2 = make(x)
            t = self.evaluate(R2, fa, fb)
            return -t["objective"] + (0 if t["feasible"] else 1.0)

        r = minimize(f, np.zeros(4), method="Nelder-Mead",
                     options={"maxfev": iters, "xatol": 1e-3, "fatol": 1e-4, "initial_simplex": np.vstack([np.zeros(4), np.eye(4) * 0.5])})
        R2 = make(r.x)
        return R2 if self.feasible(R2, fb)[0] else R

    def align(self, fa: FrameFeats, fb: FrameFeats, res: float = 1.0, refine: bool = True,
              structure_cands: list[AlignResult] | None = None) -> AlignResult:
        # two reliable circle anchors: allow a wider (resolution-capped) scale range for this pair
        saved = self.b.max_scale
        widened = (fa.circle is not None and fb.circle is not None and self.b.anchor_max_scale
                   and self.b.anchor_max_scale > self.b.max_scale)
        if widened:
            self.b.max_scale = self.b.anchor_max_scale
        try:
            return self._align(fa, fb, res, refine, structure_cands, widened)
        finally:
            self.b.max_scale = saved

    def _align(self, fa, fb, res, refine, structure_cands, widened) -> AlignResult:
        cands: list[AlignResult] = [AlignResult(R=G.identity(), method="identity", score=0.0)]
        cands += structure_cands if structure_cands is not None else self.search_structure(fa, fb, res=res)
        for est in (self.estimate_semantic(fa, fb), self.estimate_mask(fa, fb), self.estimate_circle(fa, fb)):
            if est is not None:
                cands.append(est)
        mask_pivot = None
        if fa.mask is not None and fa.mask.max() > 0.5:
            k = cv2.moments((fa.mask > 0.5).astype(np.uint8))
            mask_pivot = (k["m10"] / k["m00"] / self.c, k["m01"] / k["m00"] / self.c)
        scored = []
        for c in cands:
            pivot = c.terms.get("pivot", mask_pivot)  # circle: clamp scale about A's hub (keeps hubs concentric)
            R, notes = self.clamp(c.R, fb, pivot)
            t = self.evaluate(R, fa, fb)
            scored.append((t["objective"] if t["feasible"] else -1e9, R, c, t, notes))
        scored.sort(key=lambda z: -z[0])
        obj, R, c, t, notes = scored[0]
        if refine and c.method != "identity":
            R = self.refine(R, fa, fb)
            t = self.evaluate(R, fa, fb)
        if widened:
            notes = notes + [f"circle anchors on both sides: scale bound widened to {self.b.max_scale:.2f}"]
        res_ = AlignResult(R=R, method=c.method, score=t["objective"], terms={**c.terms, **t},
                           feasible=bool(t["feasible"]), notes=notes)
        res_.terms.pop("pivot", None)
        res_.terms["scale_bound"] = self.b.max_scale
        res_.terms["candidates"] = [{"method": z[2].method, "objective": float(z[0]) if z[0] > -1e8 else None}
                                    for z in scored]
        return res_
