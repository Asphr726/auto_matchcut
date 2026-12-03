"""Cross-video landmark correspondence, computed ONCE at the anchor frames.

1. Outer contour of each subject's main component, resampled by arc length
   (A: n points; B: 4n dense samples), common (positive signed-area) winding.
2. Cyclic start search on size-normalised shapes (point distance + tangent term),
   then an order-preserving dynamic-programming refinement (monotone, cyclic, with a
   stretch penalty) so correspondences never cross and unequal local arc lengths are
   absorbed smoothly.
3. Interior landmarks from a common normalised parameterisation when both subjects
   are star-convex about their centres (rings at fixed fractions of the
   centre->contour rays), plus an outer ring just outside the silhouette that carries
   the soft edge. Star-convex pairs get a *structured* polar mesh (fold-free by
   construction); other shapes fall back to a Delaunay mesh validated later.
4. Persistent IDs, per-pair confidences, and topology statistics.

No dense flow (RAFT/LK) is ever run *between* the two unrelated anchor images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import masks as MK


@dataclass
class LandmarkSet:
    pa: np.ndarray            # (L, 2) A anchor positions (canvas px)
    pb: np.ndarray            # (L, 2) B anchor positions
    kind: list[str]           # center | ring | contour | outer | manual
    cidx: np.ndarray          # contour index per landmark (-1 for center/manual)
    frac: np.ndarray          # radial fraction (0 centre, 1 contour, >1 outer ring)
    conf: np.ndarray          # (L,) pair confidence in [0, 1]
    tris: np.ndarray | None   # (T, 3) structured connectivity (None -> Delaunay later)
    star: bool
    stats: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.pa)

    def contour_ids(self) -> np.ndarray:
        return np.array([i for i, k in enumerate(self.kind) if k == "contour"])


class CorrespondenceError(ValueError):
    pass


# ---------------------------------------------------------------- contours
def signed_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def outer_contour(m: np.ndarray) -> np.ndarray:
    filled, _ = MK.main_component(m)
    cs, _ = cv2.findContours(filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise CorrespondenceError("empty mask")
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    if len(c) < 8:
        raise CorrespondenceError("subject contour too small")
    # light smoothing of the pixel staircase (circular)
    k = 2
    c = np.stack([np.convolve(np.concatenate([c[-k:, d], c[:, d], c[:k, d]]), np.ones(2 * k + 1) / (2 * k + 1), "valid")
                  for d in range(2)], 1)
    return canonical_contour(c)


def canonical_contour(P: np.ndarray) -> np.ndarray:
    """Common winding (positive signed area in image coordinates) for any input order."""
    P = np.asarray(P, np.float64)
    return P[::-1].copy() if signed_area(P) < 0 else P


def resample_closed(P: np.ndarray, n: int, start_angle_from: np.ndarray | None = None) -> np.ndarray:
    """Arc-length resampling of a closed polyline to n points. If ``start_angle_from`` (a
    centre) is given, the first sample is the contour point closest to angle 0 (deterministic)."""
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if start_angle_from is not None:
        ang = np.arctan2(P[:, 1] - start_angle_from[1], P[:, 0] - start_angle_from[0])
        i0 = int(np.argmin(np.abs(ang)))
        s0 = s[i0]
    else:
        s0 = 0.0
    t = (s0 + np.arange(n) * L / n) % L
    x = np.interp(t, s, Q[:, 0])
    y = np.interp(t, s, Q[:, 1])
    return np.stack([x, y], 1)


def tangents(P: np.ndarray) -> np.ndarray:
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    return T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)


def normalise(P: np.ndarray, center, size) -> np.ndarray:
    return (P - np.asarray(center)) / size


# ---------------------------------------------------------------- matching
def match_contours(A: np.ndarray, Bd: np.ndarray, ratio: int, tangent_w: float = 0.3,
                   stretch_w: float = 0.05, max_step: int | None = None) -> tuple[np.ndarray, dict]:
    """A: (n,2) normalised, Bd: (n*ratio, 2) normalised dense samples (same winding).
    Returns j (n,) monotone cyclic indices into Bd."""
    n, M = len(A), len(Bd)
    max_step = max_step or 2 * ratio - 1
    ta, tb = tangents(A), tangents(Bd)
    D2 = ((A[:, None, :] - Bd[None, :, :]) ** 2).sum(-1)                 # (n, M)
    Ct = 1.0 - (ta[:, None, :] * tb[None, :, :]).sum(-1)                 # (n, M) in [0, 2]
    C = D2 + tangent_w * Ct
    # 1) cyclic start search with uniform spacing
    base = (np.arange(n) * ratio)
    costs = np.array([C[np.arange(n), (o + base) % M].mean() for o in range(M)])
    o_best = int(np.argmin(costs))
    # 2) monotone DP refinement around the best start
    best = None
    steps = np.arange(1, max_step + 1)
    pen = stretch_w * ((steps - ratio) / ratio) ** 2
    for j0 in range(o_best - ratio // 2 - 1, o_best + ratio // 2 + 2):
        cols = (j0 + np.arange(M)) % M                                    # unrolled B order
        Cu = C[:, cols]
        INF = 1e18
        Dp = np.full((n, M), INF)
        arg = np.zeros((n, M), np.int64)
        Dp[0, 0] = Cu[0, 0]
        for i in range(1, n):
            prev = Dp[i - 1]
            cand = np.full((len(steps), M), INF)
            for si, d in enumerate(steps):
                cand[si, d:] = prev[:-d] + pen[si]
            k = np.argmin(cand, axis=0)
            Dp[i] = cand[k, np.arange(M)] + Cu[i]
            arg[i] = steps[k]
        # closure: last -> first (r = M) must also be a legal step
        close = np.full(M, INF)
        for si, d in enumerate(steps):
            r = M - d
            if 0 <= r < M:
                close[r] = Dp[n - 1, r] + pen[si]
        r_last = int(np.argmin(close))
        tot = float(close[r_last])
        if best is None or tot < best[0]:
            r_idx = np.zeros(n, np.int64)
            r_idx[-1] = r_last
            for i in range(n - 1, 0, -1):
                r_idx[i - 1] = r_idx[i] - arg[i, r_idx[i]]
            best = (tot, (j0 + r_idx) % M, j0)
    tot, j, j0 = best
    d = np.sqrt(D2[np.arange(n), j])
    cos_t = (ta * tb[j]).sum(-1)
    return j, {"cyclic_offset": o_best, "dp_start": int(j0 % M), "mean_cost": tot / n,
               "rms_distance": float(np.sqrt((d ** 2).mean())), "dist": d, "cos_tangent": cos_t}


def is_monotone_cyclic(j: np.ndarray, M: int) -> bool:
    d = np.diff(np.concatenate([j, j[:1] + M])) % M
    return bool((d > 0).all() and d.sum() == M)


# ---------------------------------------------------------------- interior structure
def pole_of_inaccessibility(binary: np.ndarray) -> np.ndarray:
    dt = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return np.array([float(x), float(y)])


def star_center(binary: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(binary)
    c = np.array([xs.mean(), ys.mean()])
    xi, yi = int(round(c[0])), int(round(c[1]))
    if 0 <= yi < binary.shape[0] and 0 <= xi < binary.shape[1] and binary[yi, xi]:
        return c
    return pole_of_inaccessibility(binary)


def star_convex(binary: np.ndarray, center: np.ndarray, contour: np.ndarray, tol: float = 0.985) -> bool:
    """Every centre->contour segment lies inside the (slightly dilated) mask, and the
    contour angle around the centre is strictly monotone."""
    dil = cv2.dilate(binary.astype(np.uint8), np.ones((5, 5), np.uint8))
    ts = np.linspace(0.05, 0.97, 24)
    P = center[None, None] + ts[None, :, None] * (contour[:, None, :] - center[None, None])
    xi = np.clip(np.rint(P[..., 0]).astype(int), 0, binary.shape[1] - 1)
    yi = np.clip(np.rint(P[..., 1]).astype(int), 0, binary.shape[0] - 1)
    inside = dil[yi, xi].mean()
    ang = np.unwrap(np.arctan2(contour[:, 1] - center[1], contour[:, 0] - center[0]))
    da = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
    return bool(inside >= tol and (da > 0).all())


def _visible_from(binary, center, contour, tol=0.985) -> bool:
    dil = cv2.dilate(binary.astype(np.uint8), np.ones((5, 5), np.uint8))
    ts = np.linspace(0.05, 0.97, 24)
    P = center[None, None] + ts[None, :, None] * (contour[:, None, :] - center[None, None])
    xi = np.clip(np.rint(P[..., 0]).astype(int), 0, binary.shape[1] - 1)
    yi = np.clip(np.rint(P[..., 1]).astype(int), 0, binary.shape[0] - 1)
    return bool(dil[yi, xi].mean() >= tol)


def structured_mesh(n: int, n_layers: int) -> np.ndarray:
    """Polar mesh: index 0 = centre, then n_layers rings of n points (inner -> outer)."""
    tris = []
    L1 = 1
    for i in range(n):
        tris.append((0, L1 + i, L1 + (i + 1) % n))
    for k in range(n_layers - 1):
        a0, b0 = 1 + k * n, 1 + (k + 1) * n
        for i in range(n):
            i1 = (i + 1) % n
            tris.append((a0 + i, b0 + i, b0 + i1))
            tris.append((a0 + i, b0 + i1, a0 + i1))
    return np.asarray(tris, np.int64)


def _outer_normal_ring(P: np.ndarray, delta: float) -> np.ndarray:
    T = tangents(P)
    N = np.stack([T[:, 1], -T[:, 0]], 1)  # outward for positive signed area in image coords
    return P + delta * N


def match_anchor_landmarks(mask_a: np.ndarray, mask_b: np.ndarray, n: int = 64, rings=(0.4, 0.75),
                           outer_px: float = 10.0, manual: tuple[np.ndarray, np.ndarray] | None = None
                           ) -> LandmarkSet:
    """Masks in canvas coordinates (float coverage). Returns paired landmarks."""
    ba, sta = MK.main_component(mask_a)
    bb, stb = MK.main_component(mask_b)
    if sta["area"] < 64 or stb["area"] < 64:
        raise CorrespondenceError("subject mask is empty or too small")
    ca_dense = outer_contour(mask_a)
    cb_dense = outer_contour(mask_b)
    cen_a, cen_b = star_center(ba > 0), star_center(bb > 0)
    size_a, size_b = np.sqrt(ba.sum()), np.sqrt(bb.sum())
    ratio = 4
    A = resample_closed(ca_dense, n, start_angle_from=cen_a)
    Bd = resample_closed(cb_dense, n * ratio, start_angle_from=cen_b)
    j, mst = match_contours(normalise(A, cen_a, size_a), normalise(Bd, cen_b, size_b), ratio)
    B = Bd[j]
    star = (star_convex(ba > 0, cen_a, ca_dense) and star_convex(bb > 0, cen_b, cb_dense)
            and manual is None)
    conf_c = np.exp(-(mst["dist"] ** 2) / 0.05) * (0.5 + 0.5 * np.clip(mst["cos_tangent"], -1, 1))
    pa, pb, kind, cidx, frac, conf = [], [], [], [], [], []

    def add(P, Q, k, ci, fr, cf):
        pa.append(P); pb.append(Q); kind.extend([k] * len(P)); cidx.append(ci); frac.append(fr); conf.append(cf)

    ar = np.arange(n)
    if star:
        add(cen_a[None], cen_b[None], "center", np.array([-1]), np.array([0.0]), np.array([1.0]))
        for f in sorted(rings):
            add(cen_a + f * (A - cen_a), cen_b + f * (B - cen_b), "ring", ar, np.full(n, f), conf_c)
        add(A, B, "contour", ar, np.ones(n), conf_c)
        ra = np.linalg.norm(A - cen_a, axis=1, keepdims=True)
        rb = np.linalg.norm(B - cen_b, axis=1, keepdims=True)
        oa = cen_a + (A - cen_a) * (1 + outer_px / np.maximum(ra, 1))
        ob = cen_b + (B - cen_b) * (1 + outer_px / np.maximum(rb, 1))
        add(oa, ob, "outer", ar, 1 + outer_px / np.maximum(ra[:, 0], 1), conf_c)
        tris = structured_mesh(n, len(rings) + 2)
    else:
        # a centre landmark only if every contour point is visible from it in BOTH shapes
        if _visible_from(ba > 0, cen_a, ca_dense) and _visible_from(bb > 0, cen_b, cb_dense):
            add(cen_a[None], cen_b[None], "center", np.array([-1]), np.array([0.0]), np.array([1.0]))
        add(A, B, "contour", ar, np.ones(n), conf_c)
        add(_outer_normal_ring(A, outer_px), _outer_normal_ring(B, outer_px), "outer", ar,
            np.full(n, 1.0 + 1e-3), conf_c)
        tris = None
        if manual is not None and len(manual[0]):
            add(np.asarray(manual[0], float), np.asarray(manual[1], float), "manual",
                np.full(len(manual[0]), -1), np.full(len(manual[0]), 0.5), np.ones(len(manual[0])))
    ls = LandmarkSet(pa=np.concatenate(pa), pb=np.concatenate(pb), kind=kind, cidx=np.concatenate(cidx),
                     frac=np.concatenate(frac), conf=np.concatenate(conf), tris=tris, star=bool(star))
    ls.stats = {"n_contour": n, "n_landmarks": ls.n, "star_convex": bool(star),
                "shape_residual": mst["rms_distance"], "mean_cost": mst["mean_cost"],
                "cyclic_offset": mst["cyclic_offset"], "monotone": is_monotone_cyclic(j, len(Bd)),
                "mean_confidence": float(conf_c.mean()), "min_confidence": float(conf_c.min()),
                "topology_a": sta, "topology_b": stb, "center_a": cen_a.tolist(), "center_b": cen_b.tolist(),
                "contour_b_dense_index": j.tolist()}
    return ls
