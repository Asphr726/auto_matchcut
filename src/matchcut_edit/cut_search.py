"""Cut-point search over (tA, tB) pairs (LearningToCut-style grid formulation with a
training-free score), with alignment estimated *per candidate* (spec Stage 1/2).

Cost (lower = better; spec §3; unmeasurable terms are dropped and the remaining
weights renormalised, never filled with a fake 0):

  E = 0.45 structure/shape mismatch   (1 - structure NCC after alignment [, 1 - mask IoU])
    + 0.20 layout mismatch            (1 - DINOv2 patch-layout cosine after alignment)
    + 0.20 transform penalty          (|log s|, |theta|, shift; infeasible -> 1)
    + 0.10 temporal instability       (within-clip DIS flow magnitude around the cut)
    + 0.05 frame quality              (dark / blurry cut frames)
   [+ 0.05 distance from anchor times (only if supplied)]
   [+ 0.15 motion-direction mismatch  (match_type=motion, Netflix h4-style)]
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import features as F
from . import geometry as G
from . import framing, media, shots
from .alignment import AlignBounds, Aligner, FrameFeats
from .schema import PairConfig

ANALYSIS_WIDTH = 320


@dataclass
class ClipData:
    path: str
    info: media.VideoInfo
    frames: np.ndarray              # (N,h,w,3) analysis frames in the clip's own pixel space
    an_to_canvas: np.ndarray        # analysis px -> full canvas px (native framing)
    shots: list
    quality: dict
    flow: dict
    dino: np.ndarray | None = None      # (N,gh,gw,D)
    dino_global: np.ndarray | None = None
    saliency: np.ndarray | None = None  # (N,h,w) float [0,1]
    weight: np.ndarray | None = None    # ignore-region weights (h,w)
    smaps: dict = field(default_factory=dict)
    circles: dict = field(default_factory=dict)  # frame index -> raw detect_circle() result (cache)
    crop: tuple = (0.0, 0.0, 1.0, 1.0)  # active picture (normalised, in the full frame)
    ignore_boxes: list = field(default_factory=list)
    saliency_source: str | None = None  # "birefnet" | "user_bbox" | None

    @property
    def n(self):
        return len(self.frames)

    @property
    def wh(self):
        return (self.frames.shape[2], self.frames.shape[1])


@dataclass
class CutResult:
    frame_index_a_last: int
    frame_index_b_first: int
    time_a_s: float
    time_b_s: float
    transform_b_to_a: np.ndarray  # (2,3) similarity on the output canvas (R)
    score_terms: dict
    cost: float
    confidence_label: str
    fallback_reason: str | None
    method: str
    notes: list = field(default_factory=list)
    top_candidates: list = field(default_factory=list)
    segment_a: tuple = (0, 0)  # [start, end) frames of A used
    segment_b: tuple = (0, 0)
    cost_surface: dict | None = None
    runtime_s: float = 0.0
    push_in: float = 1.0       # shared zoom about the canvas centre at the cut (A ends / B starts zoomed)


def b_motion_after(B: "ClipData", j: int, k: int) -> float:
    """Mean flow magnitude over B frames j+1..j+k (flow i-1 -> i), i.e. motion the viewer
    actually sees after the in-point (excludes the flow across a preceding shot cut)."""
    sl = B.flow["mag"][j + 1:j + 1 + k]
    return float(np.mean(sl)) if len(sl) else 0.0


def mask_reliable(s: np.ndarray) -> bool:
    m = s > 0.5
    area = m.mean()
    if not (0.01 <= area <= 0.6):
        return False
    conf = np.abs(2 * s - 1).mean()
    n, _ = cv2.connectedComponents(m.astype(np.uint8))
    return conf > 0.8 and n - 1 <= 6


def _to_crop_norm(b, crop):
    """Normalised box in the full frame -> normalised box in the active (cropped) frame."""
    cx0, cy0, cx1, cy1 = crop
    w, h = cx1 - cx0, cy1 - cy0
    x0, y0, x1, y1 = (b[0] - cx0) / w, (b[1] - cy0) / h, (b[2] - cx0) / w, (b[3] - cy0) / h
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _crop_tokens(d: np.ndarray, crop) -> np.ndarray:
    """Resample a (N,gh,gw,C) token grid computed on the full frame to the active area."""
    if crop == (0.0, 0.0, 1.0, 1.0):
        return d
    N, gh, gw, C = d.shape
    x0, y0, x1, y1 = crop
    ngh = max(4, int(round(gh * (y1 - y0))))
    ngw = max(4, int(round(gw * (x1 - x0))))
    ys = (y0 + (np.arange(ngh) + 0.5) / ngh * (y1 - y0)) * gh - 0.5
    xs = (x0 + (np.arange(ngw) + 0.5) / ngw * (x1 - x0)) * gw - 0.5
    X, Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    out = np.empty((N, ngh, ngw, C), np.float32)
    for n in range(N):
        for k0 in range(0, C, 4):
            out[n, ..., k0:k0 + 4] = cv2.remap(np.ascontiguousarray(d[n, ..., k0:k0 + 4]), X, Y, cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_REPLICATE).reshape(ngh, ngw, -1)
    out /= np.linalg.norm(out, axis=-1, keepdims=True) + 1e-9
    return out


def box_mask(boxes, wh, invert=False) -> np.ndarray | None:
    if not boxes:
        return None
    w, h = wh
    m = np.zeros((h, w), np.float32)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h):int(math.ceil(y1 * h)), int(x0 * w):int(math.ceil(x1 * w))] = 1
    return 1 - m if invert else m


class PairAnalysis:
    def __init__(self, cfg: PairConfig, cache_dir: str = "cache", features: dict | None = None, log=print):
        self.cfg = cfg
        e = cfg.edit
        self.fps = e.output_fps
        self.log = log
        self.notes: list[str] = []
        self.A = self._load(cfg.video_a, cache_dir, features, cfg.ignore_a, cfg.anchor_a.bbox_xyxy_norm)
        self.B = self._load(cfg.video_b, cache_dir, features, cfg.ignore_b, cfg.anchor_b.bbox_xyxy_norm)
        a_act = (self.A.info.width * (self.A.crop[2] - self.A.crop[0]), self.A.info.height * (self.A.crop[3] - self.A.crop[1]))
        self.plan = framing.plan_canvas(a_act, (e.output_width, e.output_height), e.canvas_mode)
        self.canvas = self.plan.canvas_wh
        for cd in (self.A, self.B):
            cd.an_to_canvas = G.cover_fit(cd.wh, self.canvas)
        self.c = ANALYSIS_WIDTH / self.canvas[0]
        self.aligner = Aligner(self.canvas, self.c,
                               AlignBounds(min_scale=e.min_scale, max_scale=e.max_scale, max_rot_deg=e.max_rot_deg,
                                           max_push_in=e.max_push_in,
                                           anchor_max_scale=self._anchor_scale_cap()))
        if self.A.dino is None or self.B.dino is None:
            self.notes.append("DINOv2 features unavailable -> layout term dropped")
        if cfg.match_type == "layout":
            self.A.saliency = self.B.saliency = None
        # A frames rendered into canvas analysis space
        self.a_an_to_can_an = G.compose(G.similarity(math.log(self.c)), self.A.an_to_canvas)
        self.a_is_canvas = np.allclose(self.a_an_to_can_an, G.identity(), atol=1e-3) and \
            abs(self.A.wh[0] - self.aligner.aw) <= 1 and abs(self.A.wh[1] - self.aligner.ah) <= 1
        if self.a_is_canvas and self.A.wh != (self.aligner.aw, self.aligner.ah):
            self.a_is_canvas = False

    # ------------------------------------------------------------------ loading
    def _load(self, path, cache_dir, features, ignore, bbox) -> ClipData:
        info = media.probe(path)
        full = media.load_analysis_frames(path, self.fps, ANALYSIS_WIDTH, cache_dir)
        crop = framing.detect_active_area(full)
        frames = np.ascontiguousarray(framing.apply_crop(full, crop))
        sw, sh = frames.shape[2], frames.shape[1]
        sh_ = shots.detect_shots(frames)
        q = shots.frame_quality(frames)
        fl = F.flow_stats(frames)
        cd = ClipData(path=path, info=info, frames=frames, an_to_canvas=G.identity(), shots=sh_, quality=q, flow=fl)
        cd.crop = crop
        if crop != (0.0, 0.0, 1.0, 1.0):
            self.notes.append(f"letterbox detected in {os.path.basename(path)}: active area {tuple(round(v, 3) for v in crop)}")
        boxes = [_to_crop_norm(b, crop) for b in ignore]
        boxes = [b for b in boxes if b is not None]
        subs = framing.detect_subtitles(frames)
        if subs:
            self.notes.append(f"burned-in subtitles detected in {os.path.basename(path)}: ignoring {[tuple(round(v, 2) for v in b) for b in subs]}")
        cd.ignore_boxes = boxes + subs
        if cd.ignore_boxes:
            cd.weight = box_mask(cd.ignore_boxes, (sw, sh), invert=True)
        if features and path in features:
            z = np.load(features[path])
            fp = z["fingerprint"]
            mine = full.reshape(len(full), -1).mean(1)
            n = min(len(fp), len(mine))
            # both sides decode with the same ffmpeg filter chain -> fingerprints agree to ~1e-6;
            # a one-frame shift changes them by >0.5 even on near-static footage
            if len(fp) != len(mine) or np.abs(fp[:n] - mine[:n]).max() > 0.1:
                self.notes.append(f"feature frames do not match local decode for {path}; models ignored")
                self.log("[warn] " + self.notes[-1])
            else:
                N = len(frames)

                def fit(x):
                    x = x[:N]
                    return np.concatenate([x, np.repeat(x[-1:], N - len(x), 0)]) if len(x) < N else x

                d = fit(z["dino_patch"].astype(np.float32))
                cd.dino = _crop_tokens(d, crop)
                cd.dino_global = fit(z["dino_global"].astype(np.float32))
                if z["saliency"].size:
                    s = fit(z["saliency"].astype(np.float32) / 255.0)
                    cd.saliency = np.ascontiguousarray(framing.apply_crop(s, crop))
                    cd.saliency_source = "birefnet"
                    if cd.saliency.shape[1:] != (sh, sw):
                        cd.saliency = np.stack([cv2.resize(x, (sw, sh)) for x in cd.saliency])
        if bbox is not None:
            # user anchor overrides saliency: a filled box (constant over the clip)
            b = _to_crop_norm(bbox, crop)
            if b is not None:
                m = box_mask([b], (sw, sh))
                cd.saliency = np.repeat(m[None], len(frames), 0)
                cd.saliency_source = "user_bbox"
        return cd

    # --------------------------------------------------------------- per-frame feats
    def _anchor_scale_cap(self) -> float:
        """Widened scale bound for circle-anchored pairs, capped so B is never upsampled more
        than ``anchor_max_upsample`` x its native resolution on the canvas."""
        e = self.cfg.edit
        bw = self.B.info.width * (self.B.crop[2] - self.B.crop[0])
        bh = self.B.info.height * (self.B.crop[3] - self.B.crop[1])
        base = max(self.canvas[0] / bw, self.canvas[1] / bh)  # cover-fit scale native -> canvas
        return float(max(e.max_scale, min(e.anchor_max_scale, e.anchor_max_upsample / base)))

    def _circle_raw(self, cd: ClipData, i: int, canvas: bool):
        key = (i, canvas)
        if key not in cd.circles:
            f = cd.frames[i]
            if canvas and not self.a_is_canvas:
                f = cv2.warpAffine(f, self.a_an_to_can_an, (self.aligner.aw, self.aligner.ah), flags=cv2.INTER_AREA)
            cd.circles[key] = F.detect_circle(np.ascontiguousarray(f))
        return cd.circles[key]

    def circle_anchor(self, cd: ClipData, i: int, canvas: bool) -> dict | None:
        """Reliable circular anchor at frame i: passes the per-frame thresholds AND agrees
        (centre within 6% of the diagonal, radius within 15%) with a passing detection
        4 frames earlier or later in the same shot. Calibrated: wheels 87-98% of frames,
        0 of 262 architecture frames (see README)."""
        if not self.cfg.edit.circle_anchors or self.cfg.match_type == "layout":
            return None
        c = self._circle_raw(cd, i, canvas)

        def ok(d):
            return d is not None and d["sharpness"] >= 3.0 and d["rim_sharpness"] >= 2.0 and d["coverage"] >= 0.45

        if not ok(c):
            return None
        s0, s1 = shots.shot_of(cd.shots, i)
        wh = (self.aligner.aw, self.aligner.ah) if canvas else cd.wh
        diag = math.hypot(*wh)
        for k in (i - 4, i + 4):
            if s0 <= k < s1:
                d = self._circle_raw(cd, k, canvas)
                if ok(d) and math.hypot(c["center"][0] - d["center"][0], c["center"][1] - d["center"][1]) <= 0.06 * diag \
                        and abs(math.log(c["radius"] / d["radius"])) <= 0.15:
                    return c
        return None

    def _smaps(self, cd: ClipData, i: int, canvas: bool) -> np.ndarray:
        key = (i, canvas)
        if key not in cd.smaps:
            f = cd.frames[i]
            if canvas and not self.a_is_canvas:
                f = cv2.warpAffine(f, self.a_an_to_can_an, (self.aligner.aw, self.aligner.ah), flags=cv2.INTER_AREA)
            cd.smaps[key] = F.structure_maps(f)
        return cd.smaps[key]

    def _to_canvas_an(self, img, interp=cv2.INTER_LINEAR):
        if self.a_is_canvas:
            return img
        return cv2.warpAffine(img, self.a_an_to_can_an, (self.aligner.aw, self.aligner.ah), flags=interp)

    def feats_a(self, i: int) -> FrameFeats:
        A = self.A
        mask = None
        if A.saliency is not None and mask_reliable(A.saliency[i]):
            mask = self._to_canvas_an(A.saliency[i])
        dino = None
        if A.dino is not None:
            dino = A.dino[i]
            if not self.a_is_canvas:
                gh = dino.shape[0]
                gw = int(round(gh * self.canvas[0] / self.canvas[1]))
                # resample tokens onto the canvas token grid
                ys = (np.arange(gh) + 0.5) / gh * self.canvas[1]
                xs = (np.arange(gw) + 0.5) / gw * self.canvas[0]
                X, Y = np.meshgrid(xs, ys)
                P = G.apply(G.invert(A.an_to_canvas), np.stack([X.ravel(), Y.ravel()], 1))
                u = (P[:, 0] / A.wh[0] * dino.shape[1] - 0.5).reshape(gh, gw).astype(np.float32)
                v = (P[:, 1] / A.wh[1] * dino.shape[0] - 0.5).reshape(gh, gw).astype(np.float32)
                dino = np.stack([cv2.remap(dino[..., k], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                                 for k in range(dino.shape[-1])], -1)
                dino /= np.linalg.norm(dino, axis=-1, keepdims=True) + 1e-9
        w = None if A.weight is None else self._to_canvas_an(A.weight, cv2.INTER_NEAREST)
        return FrameFeats(smaps=self._smaps(A, i, True), to_canvas=G.compose(G.similarity(-math.log(self.c))),
                          wh=(self.aligner.aw, self.aligner.ah), dino=dino, mask=mask, weight=w,
                          circle=self.circle_anchor(A, i, True))

    def feats_b(self, j: int) -> FrameFeats:
        B = self.B
        mask = B.saliency[j] if (B.saliency is not None and mask_reliable(B.saliency[j])) else None
        return FrameFeats(smaps=self._smaps(B, j, False), to_canvas=B.an_to_canvas, wh=B.wh,
                          dino=None if B.dino is None else B.dino[j], mask=mask, weight=B.weight,
                          circle=self.circle_anchor(B, j, False))

    # ------------------------------------------------------------------ validity
    def valid_a(self) -> np.ndarray:
        e = self.cfg.edit
        need = max(1, int(round(e.min_pre_a_s * self.fps)))
        ok = np.zeros(self.A.n, bool)
        for i in range(self.A.n):
            s, _ = shots.shot_of(self.A.shots, i) if e.clip_to_shot else (0, self.A.n)
            ok[i] = (i - s + 1) >= need
        return ok

    def valid_b(self) -> np.ndarray:
        e = self.cfg.edit
        need = max(1, int(round(max(e.min_post_b_s, e.hold_s + min(e.release_duration_s, e.min_release_s)) * self.fps)))
        ok = np.zeros(self.B.n, bool)
        for j in range(self.B.n):
            _, t = shots.shot_of(self.B.shots, j) if e.clip_to_shot else (0, self.B.n)
            ok[j] = (t - j) >= need
        return ok

    def segments(self, i: int, j: int) -> tuple[tuple[int, int], tuple[int, int]]:
        e = self.cfg.edit
        pre = int(round(e.pre_a_s * self.fps))
        post = int(round(e.post_b_s * self.fps))
        sa, _ = shots.shot_of(self.A.shots, i) if e.clip_to_shot else (0, self.A.n)
        _, tb = shots.shot_of(self.B.shots, j) if e.clip_to_shot else (0, self.B.n)
        return (max(sa, i - pre + 1), i + 1), (j, min(tb, j + post))

    # ------------------------------------------------------------------ cost
    def cost_terms(self, i: int, j: int, align_terms: dict, R, masks=(False, False)) -> dict:
        e = self.cfg.edit
        t = {}
        st = align_terms["structure"]
        shape = [1 - float(np.clip(st, 0, 1))]
        if align_terms.get("mask_iou") is not None:
            shape.append(1 - align_terms["mask_iou"])
        elif masks[0] != masks[1]:
            # a clear subject on one side only: the anchor has nothing to land on -> full shape mismatch
            shape.append(1.0)
        if align_terms.get("circle") is not None:  # both sides have a circle anchor: concentricity
            shape.append(1 - align_terms["circle"])
        t["structure_or_shape_mismatch"] = float(np.mean(shape))
        se = align_terms.get("semantic")
        t["layout_mismatch"] = None if se is None else float(1 - np.clip(se, 0, 1))
        pen = align_terms["penalty"]["total"]
        t["transform_penalty"] = 1.0 if not align_terms["feasible"] else float(pen)
        ma = float(np.mean(self.A.flow["mag"][max(0, i - 2):i + 1]))  # motion into the A out-point (inside its shot)
        mb = b_motion_after(self.B, j, max(3, int(e.hold_s * self.fps) + 1))  # flow *after* the in-point only
        t["temporal_instability"] = float(np.clip((ma + mb) / 0.02, 0, 1))
        qa, qb = self.A.quality, self.B.quality
        dark = float(np.clip((0.12 - min(qa["luminance"][i], qb["luminance"][j])) / 0.12, 0, 1))
        blur = float(1 - min(qa["sharpness"][i], qb["sharpness"][j]))
        t["frame_quality"] = 0.6 * dark + 0.4 * blur
        if self.cfg.anchor_time_a_s is not None and self.cfg.anchor_time_b_s is not None:
            d = abs(i / self.fps - self.cfg.anchor_time_a_s) + abs(j / self.fps - self.cfg.anchor_time_b_s)
            t["distance_from_anchor"] = float(np.clip(d / 2.0, 0, 1))
        else:
            t["distance_from_anchor"] = None
        if self.cfg.match_type == "motion":
            va = self.A.flow["vec"][i]
            vb = self.B.flow["vec"][min(j + 1, self.B.n - 1):min(j + 4, self.B.n)].mean(0) if j + 1 < self.B.n else self.B.flow["vec"][j]
            vb = G.apply(G.similarity(0, G.SimParams.of(R).theta), [vb])[0]
            if np.linalg.norm(va) > 1e-3 and np.linalg.norm(vb) > 1e-3:
                cos = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
                t["motion_mismatch"] = (1 - cos) / 2
            else:
                t["motion_mismatch"] = None
        return t

    WEIGHTS = {"structure_or_shape_mismatch": 0.45, "layout_mismatch": 0.20, "transform_penalty": 0.20,
               "temporal_instability": 0.10, "frame_quality": 0.05, "distance_from_anchor": 0.05,
               "motion_mismatch": 0.15}

    def total_cost(self, terms: dict) -> float:
        num = sum(self.WEIGHTS[k] * v for k, v in terms.items() if v is not None and k in self.WEIGHTS)
        den = sum(self.WEIGHTS[k] for k, v in terms.items() if v is not None and k in self.WEIGHTS)
        return num / den

    def evaluate_pair(self, i: int, j: int, res: float, refine: bool) -> dict:
        fa, fb = self.feats_a(i), self.feats_b(j)
        al = self.aligner.align(fa, fb, res=res, refine=refine)
        terms = self.cost_terms(i, j, al.terms, al.R, (fa.mask is not None, fb.mask is not None))
        raw = self.aligner.evaluate(G.identity(), fa, fb)
        anchors = {}
        for side, f in (("a", fa), ("b", fb)):
            cc = self.aligner.circle_canvas(f)
            anchors[f"circle_{side}"] = None if cc is None else {"center": cc[0].tolist(), "radius": float(cc[1])}
        return {"i": i, "j": j, "R": al.R, "method": al.method, "align": al.terms, "terms": terms,
                "cost": self.total_cost(terms), "notes": al.notes, "raw_terms": raw, "anchors": anchors}

    # ------------------------------------------------------------------ search
    def prune_pairs(self, I, J, keep: int):
        """Translation-tolerant cheap similarity: DINOv2 mean token + orientation histograms."""
        def ohist(cd, idx, canvas):
            h = []
            for k in idx:
                m = self._smaps(cd, k, canvas)
                # 2x2 spatial cells x orientation energy -> coarse structure layout
                K, hh, ww = m.shape
                cells = [m[:, :hh // 2, :ww // 2], m[:, :hh // 2, ww // 2:], m[:, hh // 2:, :ww // 2], m[:, hh // 2:, ww // 2:]]
                v = np.concatenate([[c[k_].sum() for k_ in range(K)] for c in cells] + [[m[k_].sum() for k_ in range(K)]])
                h.append(v / (np.linalg.norm(v) + 1e-9))
            return np.array(h)
        Ha, Hb = ohist(self.A, I, True), ohist(self.B, J, False)
        S = Ha @ Hb.T
        if self.A.dino_global is not None and self.B.dino_global is not None:
            S = 0.5 * S + 0.5 * (self.A.dino_global[I] @ self.B.dino_global[J].T)
        flat = np.argsort(-S, axis=None)[:keep]
        return [(int(I[a]), int(J[b])) for a, b in zip(*np.unravel_index(flat, S.shape))], S

    def search(self) -> CutResult:
        t0 = time.time()
        cfg, e = self.cfg, self.cfg.edit
        notes = list(self.notes)
        if cfg.fixed_cut_a_s is not None and cfg.fixed_cut_b_s is not None:
            i = int(np.clip(round(cfg.fixed_cut_a_s * self.fps), 0, self.A.n - 1))
            j = int(np.clip(round(cfg.fixed_cut_b_s * self.fps), 0, self.B.n - 1))
            best = self.evaluate_pair(i, j, res=1.0, refine=True)
            return self._result(best, [best], None, notes + ["fixed cut times supplied (search bypassed)"], t0, "fixed")
        va, vb = self.valid_a(), self.valid_b()
        if cfg.anchor_time_a_s is not None and e.max_anchor_drift_s:
            va &= np.abs(np.arange(self.A.n) / self.fps - cfg.anchor_time_a_s) <= e.max_anchor_drift_s
        if cfg.anchor_time_b_s is not None and e.max_anchor_drift_s:
            vb &= np.abs(np.arange(self.B.n) / self.fps - cfg.anchor_time_b_s) <= e.max_anchor_drift_s
        if not va.any() or not vb.any():
            i = self.A.n - 1
            j = 0
            best = self.evaluate_pair(i, j, res=1.0, refine=False)
            best["R"] = G.identity()
            best["method"] = "identity"
            best["align"] = {**self.aligner.evaluate(G.identity(), self.feats_a(i), self.feats_b(j))}
            best["terms"] = self.cost_terms(i, j, best["align"], best["R"])
            best["cost"] = self.total_cost(best["terms"])
            return self._result(best, [best], None, notes + ["no valid candidate window"], t0, "fallback",
                                fallback="empty candidate window: cut at end of A / start of B, identity transform")
        stride = max(1, int(round(self.fps / e.search_fps)))
        I = np.flatnonzero(va)[::-1][::stride][::-1]
        J = np.flatnonzero(vb)[::stride]
        n_pairs = len(I) * len(J)
        keep = int(min(n_pairs, max(120, 0.3 * n_pairs), 600))
        pairs, S = self.prune_pairs(I, J, keep)
        self.log(f"[search] coarse grid {len(I)}x{len(J)}={n_pairs} pairs, evaluating top {len(pairs)} after pruning")
        coarse = [self.evaluate_pair(i, j, res=0.5, refine=False) for i, j in pairs]
        surface = np.full((len(I), len(J)), np.nan)
        ia = {v: k for k, v in enumerate(I)}
        jb = {v: k for k, v in enumerate(J)}
        for c in coarse:
            surface[ia[c["i"]], jb[c["j"]]] = c["cost"]
        coarse.sort(key=lambda c: c["cost"])

        def distinct(c, chosen):  # B in-points must differ by ~0.5 s, A out-points by ~1.5 s
            return all(((c["i"] - s["i"]) / (1.5 * self.fps)) ** 2 + ((c["j"] - s["j"]) / (0.5 * self.fps)) ** 2 >= 1
                       for s in chosen)

        # non-maximum suppression in time
        seeds = []
        for c in coarse:
            if distinct(c, seeds):
                seeds.append(c)
            if len(seeds) >= 6:
                break
        r = e.refine_radius_frames
        fine = {}
        for s in seeds:
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    i, j = s["i"] + di, s["j"] + dj
                    if 0 <= i < self.A.n and 0 <= j < self.B.n and va[i] and vb[j] and (i, j) not in fine:
                        fine[(i, j)] = self.evaluate_pair(i, j, res=1.0, refine=False)
        fl = sorted(fine.values(), key=lambda c: c["cost"])
        if not fl:  # cannot happen with valid seeds, but never crash: use the best coarse seed
            fl = [self.evaluate_pair(seeds[0]["i"], seeds[0]["j"], res=1.0, refine=False)]
        # final: nelder-mead refine of the best few distinct ones
        final = []
        for c in fl:
            if distinct(c, final):
                final.append(c)
            if len(final) >= 5:
                break
        final = [self.evaluate_pair(c["i"], c["j"], res=1.0, refine=True) for c in final]
        final.sort(key=lambda c: c["cost"])
        best = final[0]
        surf = {"a_frames": I.tolist(), "b_frames": J.tolist(), "cost": surface.tolist(), "prune_similarity": S.tolist()}
        return self._result(best, final, surf, notes, t0, "search")

    def _result(self, best, top, surface, notes, t0, mode, fallback=None) -> CutResult:
        i, j = best["i"], best["j"]
        seg_a, seg_b = self.segments(i, j)
        al = best["align"]
        conf = confidence(al, best["terms"])
        fb_reason = fallback
        R = best["R"]
        push = float(al.get("push_in") or 1.0)
        if fb_reason is None and (not al["feasible"] or best["method"] == "identity"):
            fb_reason = "no feasible/better alignment found: identity transform (raw framing) used"
        if fb_reason is not None:
            R = G.identity()
            push = 1.0
            conf = "low"
        allnotes = notes + list(best["notes"])
        return CutResult(
            frame_index_a_last=i, frame_index_b_first=j, time_a_s=i / self.fps, time_b_s=j / self.fps,
            transform_b_to_a=R, score_terms={**best["terms"], "align": _jsonable(al),
                                             "raw_identity": _jsonable(best["raw_terms"]),
                                             "anchors": _jsonable(best.get("anchors", {}))},
            cost=best["cost"], confidence_label=conf, fallback_reason=fb_reason,
            method="identity" if fb_reason is not None else best["method"],
            notes=allnotes,
            top_candidates=[{"frame_a": c["i"], "frame_b": c["j"], "time_a_s": c["i"] / self.fps,
                             "time_b_s": c["j"] / self.fps, "cost": c["cost"], "method": c["method"],
                             "transform": np.asarray(c["R"]).tolist(), "push_in": c["align"].get("push_in"),
                             "terms": c["terms"]} for c in top],
            segment_a=seg_a, segment_b=seg_b, cost_surface=surface, runtime_s=time.time() - t0, push_in=push)


def confidence(al: dict, terms: dict) -> str:
    """Heuristic label from independently measurable quantities (not a probability).
    A strongly agreeing anchor (concentric circles, or overlapping subject masks) counts as
    evidence on its own, because structure/semantic similarity of two *different* worlds
    is legitimately low for a good graphic match."""
    if not al.get("feasible", False):
        return "low"
    st = al.get("structure", 0) or 0
    se = al.get("semantic")
    anchor = (al.get("circle") or 0) > 0.8 or (al.get("mask_iou") or 0) > 0.5
    if anchor and terms["transform_penalty"] < 0.9:
        return "high" if (st > 0.3 or (se is not None and se > 0.3)) else "medium"
    good = st > 0.45 and (se is None or se > 0.35) and terms["transform_penalty"] < 0.6
    ok = st > 0.3 and terms["transform_penalty"] < 0.9
    return "high" if good else ("medium" if ok else "low")


def _jsonable(d):
    if isinstance(d, dict):
        return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d
