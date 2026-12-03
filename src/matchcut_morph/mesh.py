"""Fixed-topology mesh, piecewise-affine (and optional TPS) inverse warping, validity checks
.

Connectivity is fixed once (structured polar mesh for star-convex pairs, otherwise
Delaunay on the mean anchor landmarks with triangles outside the common foreground
removed) and never changes per frame, so there is no remeshing flicker.

Warping rasterises a *triangle-ID map* of the destination geometry once per frame
(shared rasterisation -> no cracks between triangles), builds per-pixel inverse
affine maps and samples the source with a single bilinear ``cv2.remap``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import Delaunay

SHIFT = 4  # sub-pixel bits for rasterisation
SLIVER_COND = 60.0  # edge^2/area above this in an anchor geometry -> triangle not used (height < base/30)


@dataclass
class Mesh:
    tris: np.ndarray            # (T, 3) landmark indices, positively oriented in the reference geometry
    ref: np.ndarray             # reference landmark positions (mean anchor geometry)
    kind: str                   # structured | delaunay

    @property
    def n_tris(self) -> int:
        return len(self.tris)


def tri_areas(P: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _inside(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    x = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1)
    y = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
    inb = (pts[:, 0] >= -0.5) & (pts[:, 0] <= W - 0.5) & (pts[:, 1] >= -0.5) & (pts[:, 1] <= H - 0.5)
    return mask[y, x].astype(bool) | ~inb  # off-canvas parts of a truncated subject are not "outside" it


def build_fixed_mesh(pa: np.ndarray, pb: np.ndarray, tris: np.ndarray | None = None,
                     domain_a: np.ndarray | None = None, domain_b: np.ndarray | None = None) -> Mesh:
    """Fixed connectivity from the anchor pairs. ``domain_*`` (binary, dilated subject masks)
    cull Delaunay triangles that bridge concavities in either geometry."""
    ref = 0.5 * (pa + pb)
    if tris is not None:
        kind = "structured"
        T = np.asarray(tris, np.int64)
    else:
        kind = "delaunay"
        T = Delaunay(ref).simplices.astype(np.int64)
        keep = np.ones(len(T), bool)
        for P, dom in ((pa, domain_a), (pb, domain_b)):
            if dom is None:
                continue
            # centroid and edge midpoints must lie inside the subject (+ outer ring band)
            pts = [P[T].mean(1)] + [0.5 * (P[T[:, i]] + P[T[:, (i + 1) % 3]]) for i in range(3)]
            for q in pts:
                keep &= _inside(dom, q)
        T = T[keep]
    ar = tri_areas(ref, T)
    T = np.where((ar < 0)[:, None], T[:, [0, 2, 1]], T)
    T = T[np.abs(tri_areas(ref, T)) > 1e-9]
    if kind == "delaunay":
        # a fixed mesh must be valid in BOTH anchor geometries: drop triangles that are inverted or
        # degenerate in either (the coverage check then reports what is no longer covered)
        # degenerate in either (the coverage check then reports what is no longer covered). Slivers
        # (three nearly collinear contour samples on a straight stretch) are dropped too: their
        # orientation flips under sub-pixel tracking noise while they cover almost no area.
        m = Mesh(T, ref, kind)
        T = T[~bad_triangles(m, pa) & ~bad_triangles(m, pb)]
        T = _peel_boundary_slivers(T, ref, pa, pb)
    return Mesh(tris=T, ref=ref, kind=kind)


def _peel_boundary_slivers(T, ref, pa, pb, max_iter: int = 20):
    """Drop sliver triangles that lie on the mesh boundary (repeatedly). Interior slivers are
    kept: removing them would punch holes into the subject."""
    for _ in range(max_iter):
        m = Mesh(T, ref, "delaunay")
        sl = bad_triangles(m, pa, max_cond=SLIVER_COND) | bad_triangles(m, pb, max_cond=SLIVER_COND)
        if not sl.any():
            break
        edges = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        uniq, cnt = np.unique(edges, axis=0, return_counts=True)
        boundary = {tuple(e) for e in uniq[cnt == 1]}
        on_b = np.array([any(tuple(sorted((t[i], t[(i + 1) % 3]))) in boundary for i in range(3)) for t in T])
        drop = sl & on_b
        if not drop.any():
            break
        T = T[~drop]
    return T


def validate(mesh: Mesh, *geoms: np.ndarray, min_area: float = 0.25, max_cond: float = 400.0) -> dict:
    """Signed-area / conditioning check for each geometry. A triangle is *inverted* if its
    orientation flips relative to the reference, *degenerate* if its area is tiny or its
    shape badly conditioned (edge^2/area)."""
    out = {"inverted": 0, "degenerate": 0, "ok": True}
    for P in geoms:
        a = tri_areas(P, mesh.tris)
        e = np.stack([np.linalg.norm(P[mesh.tris[:, i]] - P[mesh.tris[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
        cond = (e.max(1) ** 2) / np.maximum(np.abs(a), 1e-12)
        inv = int((a <= 0).sum())
        deg = int(((a > 0) & ((a < min_area) | (cond > max_cond))).sum())
        out["inverted"] += inv
        out["degenerate"] += deg
    out["ok"] = out["inverted"] == 0 and out["degenerate"] == 0
    return out


def bad_triangles(mesh: Mesh, P: np.ndarray, min_area: float = 0.25, max_cond: float = 400.0) -> np.ndarray:
    a = tri_areas(P, mesh.tris)
    e = np.stack([np.linalg.norm(P[mesh.tris[:, i]] - P[mesh.tris[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
    cond = (e.max(1) ** 2) / np.maximum(np.abs(a), 1e-12)
    return (a <= 0) | (a < min_area) | (cond > max_cond)


def raster_ids(mesh: Mesh, dst: np.ndarray, shape_hw, bbox=None) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Triangle-ID map (int32, -1 outside) of the destination geometry within its bbox."""
    H, W = shape_hw
    if bbox is None:
        x0 = int(np.floor(max(0, dst[:, 0].min() - 1)))
        y0 = int(np.floor(max(0, dst[:, 1].min() - 1)))
        x1 = int(np.ceil(min(W, dst[:, 0].max() + 2)))
        y1 = int(np.ceil(min(H, dst[:, 1].max() + 2)))
    else:
        x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return np.full((0, 0), -1, np.int32), (0, 0, 0, 0)
    ids = np.full((y1 - y0, x1 - x0), -1, np.int32)
    P = np.rint((dst - [x0, y0]) * (1 << SHIFT)).astype(np.int32)
    for t, tri in enumerate(mesh.tris):
        cv2.fillConvexPoly(ids, P[tri], int(t), lineType=cv2.LINE_8, shift=SHIFT)
    return ids, (x0, y0, x1, y1)


def inverse_affines(mesh: Mesh, dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """(T, 2, 3) affine maps dst -> src per triangle (exact for non-degenerate triangles)."""
    D = dst[mesh.tris]                    # (T, 3, 2)
    S = src[mesh.tris]
    Dh = np.concatenate([D, np.ones((len(D), 3, 1))], 2)   # (T, 3, 3)
    det = np.linalg.det(Dh)
    good = np.abs(det) > 1e-9
    A = np.zeros((len(D), 2, 3))
    if good.any():
        sol = np.linalg.solve(Dh[good], S[good])           # (T, 3, 2): Dh @ X = S
        A[good] = np.transpose(sol, (0, 2, 1))
    return A


def warp_maps(mesh: Mesh, src: np.ndarray, dst: np.ndarray, shape_hw, ids_bbox=None):
    """Per-pixel source coordinates for the dst geometry. Returns (map_x, map_y, inside, bbox)."""
    ids, bbox = ids_bbox if ids_bbox is not None else raster_ids(mesh, dst, shape_hw)
    x0, y0, x1, y1 = bbox
    if ids.size == 0:
        return None, None, None, bbox
    A = inverse_affines(mesh, dst, src)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    inside = ids >= 0
    t = np.where(inside, ids, 0)
    a = A[t]                                               # (h, w, 2, 3)
    mx = a[..., 0, 0] * xx + a[..., 0, 1] * yy + a[..., 0, 2]
    my = a[..., 1, 0] * xx + a[..., 1, 1] * yy + a[..., 1, 2]
    mx = np.where(inside, mx, -1e4).astype(np.float32)
    my = np.where(inside, my, -1e4).astype(np.float32)
    return mx, my, inside, bbox


def tps_maps(src: np.ndarray, dst: np.ndarray, shape_hw, support: np.ndarray, bbox, smoothing: float = 1.0,
             step: int = 4):
    """Thin-plate-spline inverse map dst -> src, evaluated on a coarse grid (pixels x0+step*i)
    and interpolated at fractional grid indices (no half-pixel resize shift).
    Returns (map_x, map_y, inside, bbox, jacobian_ok)."""
    from scipy.interpolate import RBFInterpolator

    x0, y0, x1, y1 = bbox
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        return None, None, None, bbox, True
    rbf = RBFInterpolator(dst, src, kernel="thin_plate_spline", smoothing=smoothing)
    gy, gx = np.mgrid[y0:y1 + step:step, x0:x1 + step:step].astype(np.float64)
    q = rbf(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(*gx.shape, 2)
    jx = np.gradient(q[..., 0], step, axis=1) * np.gradient(q[..., 1], step, axis=0) - \
        np.gradient(q[..., 0], step, axis=0) * np.gradient(q[..., 1], step, axis=1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = xx / step, yy / step
    mx = cv2.remap(q[..., 0].astype(np.float32), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(q[..., 1].astype(np.float32), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    jpos = cv2.remap((jx > 0).astype(np.float32), fx, fy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0.5
    sup = support[y0:y1, x0:x1]
    jac_ok = bool(jpos[sup].all()) if sup.any() else True
    mx = np.where(sup, mx, -1e4).astype(np.float32)
    my = np.where(sup, my, -1e4).astype(np.float32)
    return mx, my, sup, bbox, jac_ok


def remap_layer(img: np.ndarray, mx, my, bbox, shape_hw) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``img`` (H, W, C float32) at the maps; returns full-canvas layer and its
    source-domain validity (dst pixels whose pre-image lies inside the source frame)."""
    H, W = shape_hw
    C = img.shape[2] if img.ndim == 3 else 1
    out = np.zeros((H, W, C) if img.ndim == 3 else (H, W), np.float32)
    valid = np.zeros((H, W), np.float32)
    if mx is None:
        return out, valid
    x0, y0, x1, y1 = bbox
    sub = cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sh, sw = img.shape[:2]
    v = ((mx >= -0.5) & (mx <= sw - 0.5) & (my >= -0.5) & (my <= sh - 0.5)).astype(np.float32)
    out[y0:y1, x0:x1] = sub.reshape(out[y0:y1, x0:x1].shape)
    valid[y0:y1, x0:x1] = v
    return out, valid


def warp_image(mesh: Mesh, img: np.ndarray, src: np.ndarray, dst: np.ndarray, ids_bbox=None):
    """Piecewise-affine warp of ``img`` from geometry ``src`` to ``dst`` (same canvas size)."""
    shape = img.shape[:2]
    mx, my, inside, bbox = warp_maps(mesh, src, dst, shape, ids_bbox)
    return remap_layer(img, mx, my, bbox, shape)
